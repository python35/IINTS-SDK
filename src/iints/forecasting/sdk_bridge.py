"""First-Class Core SDK Bridge: Connects Generation `v2` (`3,196 B` INT8) to `Simulator`, `IndependentSupervisor`, and `sdk2`.

Bridges the externally validated 4-cohort `v2` neural forecaster (`Micro-C12 Std INT8` + `Nano-C8 Fault-KD INT8`
+ `16 B` causal TDD-adaptive scaler + zero-heap fault-quarantined online head/CQR adapter) directly into:
1. ``iints.core.simulator.Simulator(..., predictor=SimulatorV2PredictorBridge())`` & ``IndependentSupervisor``
2. ``iints.sdk2.forecasters`` (``"iints_v2_physics_gated_int8"`` & ``"iints_v2_online_quarantined_int8"``)

Safety Boundary: ``CLINICAL_USE = False``, ``MEDICAL_DEVICE = False``. Research and in-silico simulation only.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from iints.forecasting.models.bundled_mcu_v2_weights import (
    FROZEN_OHIO_EXO_MEAN,
    FROZEN_OHIO_EXO_STD,
    load_bundled_v2_physics_gated_forecaster,
)
from iints.forecasting.models.tdd_adaptive_v2 import CausalTDDAdaptiveExogenousScaler
from iints.forecasting.models.mini_tcn import (
    MINI_QUANTILE_LEVELS,
    MiniGlucoseTCNPredictor,
    _MINI_LEVEL_WEIGHTS,
    _raw_to_noncrossing_3q_np,
    numpy_mini_tcn_features,
)
from iints.sdk2.forecasters import ForecastOutput, GlucoseForecaster, Z_90

__all__ = [
    "CLINICAL_USE",
    "MEDICAL_DEVICE",
    "V2_PREDICTOR_ALIASES",
    "SimulatorV2PredictorBridge",
    "V2PhysicsGatedSDK2Forecaster",
    "V2OnlineQuarantinedSDK2Forecaster",
    "V2PediatricAwareSDK2Forecaster",
    "resolve_v2_predictor_spec",
]

CLINICAL_USE: bool = False
MEDICAL_DEVICE: bool = False

_SIMULATOR_FEATURE_COLUMNS: List[str] = [
    "glucose_actual_mgdl",  # Note: Simulator passes algorithm-facing sensor glucose in this slot!
    "patient_iob_units",
    "patient_cob_grams",
    "effective_isf",
    "effective_icr",
    "effective_basal_rate_u_per_hr",
    "glucose_trend_mgdl_min",
]


@dataclass
class _SimulatorPhysiologyScalerView:
    """Wide physiological domain envelope for `Simulator._predictor_ood_status` (`|z| <= 4.0` check).

    Prevents `Simulator` from discarding PISA-protected neural forecasts back to its unhardened
    linear heuristic during sensor compression dips (`trend ~ -8 mg/dL/min`) or high-TDD states,
    while still rejecting non-finite or extreme unphysical corruption (`> 600 mg/dL`, `> 52 U` IOB).
    """

    _center: np.ndarray
    _scale: np.ndarray

    @classmethod
    def default(cls) -> "_SimulatorPhysiologyScalerView":
        return cls(
            _center=np.array([160.0, 4.0, 30.0, 55.0, 15.0, 1.2, 0.0], dtype=np.float64),
            _scale=np.array([115.0, 12.5, 55.0, 48.0, 16.0, 2.2, 4.5], dtype=np.float64),
        )


def _causal_sanitize_cgm_12(raw_g: Sequence[float] | np.ndarray, max_step_jump_mgdl: float = 55.0) -> np.ndarray:
    """Firmware-exact causal LOCF & single-step slew guard for a 12-step CGM window."""
    out = np.empty(12, dtype=np.float64)
    last_val = 120.0
    for v in raw_g:
        fv = float(v)
        if math.isfinite(fv) and 20.0 <= fv <= 600.0:
            last_val = fv
            break
    for i, v in enumerate(raw_g):
        fv = float(v)
        if not math.isfinite(fv) or fv < 20.0 or fv > 600.0:
            fv = last_val
        elif i > 0 and max_step_jump_mgdl > 0.0:
            diff = fv - last_val
            if diff > max_step_jump_mgdl:
                fv = last_val + max_step_jump_mgdl
            elif diff < -max_step_jump_mgdl:
                fv = last_val - max_step_jump_mgdl
        out[i] = min(600.0, max(20.0, fv))
        last_val = out[i]
    return out


class SimulatorV2PredictorBridge:
    """Drop-in Generation `v2` (`3,196 B` INT8) predictor for `iints.core.simulator.Simulator`.

    Plugs directly into ``Simulator(patient, algorithm, predictor=SimulatorV2PredictorBridge())``
    without modifying core simulator internals:
    - Reconstructs causal 2-compartment insulin activity & carb appearance from simulator IOB/COB.
    - Applies `16 B` causal TDD-adaptive exogenous scaling (`rho in [1.0, 8.0]`, $C^1$ `tanh` knee).
    - Routes clean ticks (`gate == 0`) through `Micro-C12 Std INT8` and sensor-fault/PISA ticks
      through `Nano-C8 Fault-KD INT8`.
    - Optionally adapts the `1,232 B` linear readout head & CQR offsets online with strict
      `gate >= 0.25` fault quarantine (`online_adaptation=True`).
    """

    def __init__(
        self,
        *,
        online_adaptation: bool = True,
        prediction_mode: str = "median",
        gate_mode: str = "v2",
        min_rho: float = 1.0,
        max_rho: float = 8.0,
        use_basal_tdd_prior: bool = False,
        start_minute_of_day: float = 480.0,
        step_minutes: float = 5.0,
        tau_insulin_min: float = 55.0,
        tau_carb_min: float = 40.0,
    ) -> None:
        if prediction_mode not in {"median", "risk_aware"}:
            raise ValueError("prediction_mode must be 'median' or 'risk_aware'")
        if gate_mode not in {"v2", "evolved_v3"}:
            raise ValueError("gate_mode must be 'v2' or 'evolved_v3'")
        self.online_adaptation = bool(online_adaptation)
        self.prediction_mode = str(prediction_mode)
        self.gate_mode = str(gate_mode)
        self.min_rho = float(min_rho)
        self.max_rho = float(max_rho)
        if not (0.05 <= self.min_rho <= self.max_rho):
            raise ValueError(f"Expected 0.05 <= min_rho <= max_rho, got [{self.min_rho}, {self.max_rho}].")
        self.use_basal_tdd_prior = bool(use_basal_tdd_prior)
        self.start_minute_of_day = float(start_minute_of_day)
        self.step_minutes = float(step_minutes)
        self.tau_insulin_min = float(tau_insulin_min)
        self.tau_carb_min = float(tau_carb_min)

        self.tdd_scaler, self.gated_v2, self.online_template = load_bundled_v2_physics_gated_forecaster(
            min_rho=self.min_rho,
            max_rho=max(10.0, self.max_rho),
            gate_mode=self.gate_mode,
        )
        self.clean_m = self.gated_v2.clean_specialist
        assert self.clean_m.weights is not None
        self._w0 = self.clean_m.weights["head_w"].copy()
        self._b0 = self.clean_m.weights["head_b"].copy()

        base_id = (
            "iints-v2-online-quarantined-int8"
            if self.online_adaptation
            else "iints-v2-tdd-physics-gated-int8"
        )
        if self.gate_mode == "evolved_v3":
            base_id = f"{base_id}-evolved-v3"
        if self.min_rho < 1.0:
            base_id = f"{base_id}-pediatric-rho{int(round(self.min_rho * 100)):03d}"
        self.config: Dict[str, Any] = {
            "feature_columns": list(_SIMULATOR_FEATURE_COLUMNS),
            "history_steps": 12,
            "horizon_steps": 6,
            "model_id": f"{base_id}-risk-aware" if self.prediction_mode == "risk_aware" else base_id,
            "prediction_mode": self.prediction_mode,
            "gate_mode": self.gate_mode,
            "min_rho": self.min_rho,
            "use_basal_tdd_prior": self.use_basal_tdd_prior,
            "clinical_use": False,
            "medical_device": False,
        }
        self.scaler = _SimulatorPhysiologyScalerView.default()
        self.reset()

    def reset(self) -> None:
        """Reset all per-patient streaming states (`16 B` PK/PD + `16 B` TDD + `20`-slot online ring)."""
        self._tick_count: int = 0
        self._ins_x1: float = 0.0
        self._ins_x2: float = 0.0
        self._carb_x1: float = 0.0
        self._carb_x2: float = 0.0
        self._exo_ring: Deque[np.ndarray] = deque(maxlen=12)
        self._substep_elapsed_min: float = 0.0
        self._substep_last_knot_min: float = -1e9
        self._substep_hist: List[Tuple[float, np.ndarray]] = []

        mu = np.asarray(FROZEN_OHIO_EXO_MEAN[:4], dtype=np.float64)
        sd = np.asarray(FROZEN_OHIO_EXO_STD[:4], dtype=np.float64)
        self._ref_s2 = np.maximum(mu * mu + sd * sd, 1e-12)
        self._tdd_s2 = self._ref_s2.copy()

        self._w_cur = self._w0.copy()
        self._b_cur = self._b0.copy()
        self._cqr_lo = self.gated_v2.clean_cqr_lo.copy()
        self._cqr_hi = self.gated_v2.clean_cqr_hi.copy()
        # Maturation queue per horizon: `(target_tick, feat_24, g_origin, lo_90, hi_90, gate_origin)`
        self._pending: List[Deque[Tuple[int, np.ndarray, float, float, float, float]]] = [deque() for _ in range(4)]
        self.updates_applied: int = 0
        self.fault_updates_quarantined: int = 0
        self.last_diagnostics: Dict[str, Any] = {}
        self.diagnostics_log: List[Dict[str, Any]] = []

    def get_state(self) -> Dict[str, Any]:
        """Serialize complete streaming PK/PD, TDD, and online quarantine state (`H-1` snapshot parity)."""
        return {
            "tick_count": int(self._tick_count),
            "ins_x1": float(self._ins_x1),
            "ins_x2": float(self._ins_x2),
            "carb_x1": float(self._carb_x1),
            "carb_x2": float(self._carb_x2),
            "exo_ring": [arr.tolist() for arr in self._exo_ring],
            "substep_elapsed_min": float(self._substep_elapsed_min),
            "substep_last_knot_min": float(self._substep_last_knot_min),
            "substep_hist": [(float(t), arr.tolist()) for t, arr in self._substep_hist],
            "tdd_s2": self._tdd_s2.tolist(),
            "w_cur": self._w_cur.tolist(),
            "b_cur": self._b_cur.tolist(),
            "cqr_lo": self._cqr_lo.tolist(),
            "cqr_hi": self._cqr_hi.tolist(),
            "pending": [
                [
                    (int(tt), f24.tolist(), float(go), float(lo), float(hi), float(gt))
                    for (tt, f24, go, lo, hi, gt) in dq
                ]
                for dq in self._pending
            ],
            "updates_applied": int(self.updates_applied),
            "fault_updates_quarantined": int(self.fault_updates_quarantined),
            "last_diagnostics": dict(self.last_diagnostics),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore complete streaming state from a `get_state()` snapshot."""
        if not state:
            return
        self._tick_count = int(state.get("tick_count", self._tick_count))
        self._ins_x1 = float(state.get("ins_x1", self._ins_x1))
        self._ins_x2 = float(state.get("ins_x2", self._ins_x2))
        self._carb_x1 = float(state.get("carb_x1", self._carb_x1))
        self._carb_x2 = float(state.get("carb_x2", self._carb_x2))
        if "exo_ring" in state:
            self._exo_ring = deque(
                (np.asarray(item, dtype=np.float64) for item in state["exo_ring"]),
                maxlen=12,
            )
        self._substep_elapsed_min = float(state.get("substep_elapsed_min", self._substep_elapsed_min))
        self._substep_last_knot_min = float(state.get("substep_last_knot_min", self._substep_last_knot_min))
        if "substep_hist" in state:
            self._substep_hist = [
                (float(t), np.asarray(arr, dtype=np.float64))
                for t, arr in state["substep_hist"]
            ]
        if "tdd_s2" in state:
            self._tdd_s2 = np.asarray(state["tdd_s2"], dtype=np.float64).copy()
        if "w_cur" in state:
            self._w_cur = np.asarray(state["w_cur"], dtype=np.float64).copy()
        if "b_cur" in state:
            self._b_cur = np.asarray(state["b_cur"], dtype=np.float64).copy()
        if "cqr_lo" in state:
            self._cqr_lo = np.asarray(state["cqr_lo"], dtype=np.float64).copy()
        if "cqr_hi" in state:
            self._cqr_hi = np.asarray(state["cqr_hi"], dtype=np.float64).copy()
        if "pending" in state:
            self._pending = [
                deque(
                    (int(tt), np.asarray(f24, dtype=np.float64), float(go), float(lo), float(hi), float(gt))
                    for (tt, f24, go, lo, hi, gt) in q_list
                )
                for q_list in state["pending"]
            ]
        self.updates_applied = int(state.get("updates_applied", self.updates_applied))
        self.fault_updates_quarantined = int(state.get("fault_updates_quarantined", self.fault_updates_quarantined))
        if "last_diagnostics" in state and isinstance(state["last_diagnostics"], dict):
            self.last_diagnostics = dict(state["last_diagnostics"])

    def _advance_exo_from_iob_cob(self, iob_u: float, cob_g: float, minute_of_day: float) -> np.ndarray:
        dt = 5.0  # Fixed 5-minute physical reference cadence matching frozen OhioT1DM Mini-TCN features
        iob_c = float(iob_u) if (math.isfinite(float(iob_u)) and float(iob_u) > 0.0) else 0.0
        cob_c = float(cob_g) if (math.isfinite(float(cob_g)) and float(cob_g) > 0.0) else 0.0
        a_i = math.exp(-dt / self.tau_insulin_min)
        a_c = math.exp(-dt / self.tau_carb_min)
        c_iob = dt / self.tau_insulin_min
        c_iact = (dt / self.tau_insulin_min) ** 2
        c_cob = dt / self.tau_carb_min
        c_cra = (dt / self.tau_carb_min) ** 2

        if self._tick_count == 0 and self._ins_x1 == 0.0 and self._ins_x2 == 0.0:
            # Initialize quasi-steady 2-compartment split consistent with initial IOB/COB
            self._ins_x2 = iob_c / (1.0 + c_iob)
            self._ins_x1 = iob_c - c_iob * self._ins_x2
            self._carb_x2 = cob_c / (1.0 + c_cob)
            self._carb_x1 = cob_c - c_cob * self._carb_x2
        else:
            free_i1 = a_i * self._ins_x1
            free_i2 = a_i * (self._ins_x2 + self._ins_x1)
            u_ins = float(np.clip(iob_c - (free_i1 + c_iob * free_i2), -0.5, 35.0))
            self._ins_x1 = max(0.0, free_i1 + u_ins)
            self._ins_x2 = max(0.0, free_i2)

            free_c1 = a_c * self._carb_x1
            free_c2 = a_c * (self._carb_x2 + self._carb_x1)
            u_carb = float(np.clip(cob_c - (free_c1 + c_cob * free_c2), 0.0, 400.0))
            self._carb_x1 = max(0.0, free_c1 + u_carb)
            self._carb_x2 = max(0.0, free_c2)

        ang = 2.0 * math.pi * ((minute_of_day % 1440.0) / 1440.0)
        return np.array(
            [
                iob_c,
                c_iact * self._ins_x2,
                cob_c,
                c_cra * self._carb_x2,
                math.sin(ang),
                math.cos(ang),
            ],
            dtype=np.float64,
        )

    def _peek_exo_from_iob_cob(self, iob_u: float, cob_g: float, minute_of_day: float) -> np.ndarray:
        """Evaluate 5-min exogenous vector at intermediate sub-5m step without mutating state."""
        dt = 5.0
        iob_c = float(iob_u) if (math.isfinite(float(iob_u)) and float(iob_u) > 0.0) else 0.0
        cob_c = float(cob_g) if (math.isfinite(float(cob_g)) and float(cob_g) > 0.0) else 0.0
        a_i = math.exp(-dt / self.tau_insulin_min)
        a_c = math.exp(-dt / self.tau_carb_min)
        c_iob = dt / self.tau_insulin_min
        c_iact = (dt / self.tau_insulin_min) ** 2
        c_cob = dt / self.tau_carb_min
        c_cra = (dt / self.tau_carb_min) ** 2
        if self._tick_count == 0 and self._ins_x1 == 0.0 and self._ins_x2 == 0.0:
            ix2 = iob_c / (1.0 + c_iob)
            cx2 = cob_c / (1.0 + c_cob)
        else:
            ix2 = max(0.0, a_i * (self._ins_x2 + self._ins_x1))
            cx2 = max(0.0, a_c * (self._carb_x2 + self._carb_x1))
        ang = 2.0 * math.pi * ((minute_of_day % 1440.0) / 1440.0)
        return np.array([iob_c, c_iact * ix2, cob_c, c_cra * cx2, math.sin(ang), math.cos(ang)], dtype=np.float64)

    def _resample_substep_to_5m_window(self, X_sim: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Map non-5-minute Simulator/Gym slices onto causal 5-min knots `[t - 55, ..., t]`."""
        arr = np.asarray(X_sim[0], dtype=np.float64)
        cur_row = np.where(np.isfinite(arr[-1]), arr[-1], 0.0)
        raw_g = float(arr[-1, 0])
        if not math.isfinite(raw_g) or raw_g < 20.0 or raw_g > 600.0:
            cur_row[0] = float(self._substep_hist[-1][1][0]) if self._substep_hist else 120.0
        else:
            cur_row[0] = raw_g

        if not self._substep_hist:
            self._substep_elapsed_min = 0.0
            for k in range(11):
                r_k = np.where(np.isfinite(arr[k]), arr[k], cur_row)
                gk = float(arr[k, 0])
                r_k[0] = gk if (math.isfinite(gk) and 20.0 <= gk <= 600.0) else cur_row[0]
                t_k = -float(11 - k) * self.step_minutes
                self._substep_hist.append((t_k, r_k))
        else:
            self._substep_elapsed_min += self.step_minutes

        t_now = self._substep_elapsed_min
        self._substep_hist.append((t_now, cur_row))
        cutoff = t_now - 75.0
        self._substep_hist = [it for it in self._substep_hist if it[0] >= cutoff]

        ts_arr = np.array([it[0] for it in self._substep_hist], dtype=np.float64)
        mat = np.stack([it[1] for it in self._substep_hist], axis=0)
        knots = t_now - 5.0 * np.arange(11, -1, -1, dtype=np.float64)
        out_5m = np.empty((12, arr.shape[1]), dtype=np.float64)
        for col in range(arr.shape[1]):
            out_5m[:, col] = np.interp(knots, ts_arr, mat[:, col])
        advance_5m = (t_now - self._substep_last_knot_min) >= 4.999
        if advance_5m:
            self._substep_last_knot_min = t_now
        return out_5m[None, :, :], advance_5m

    def _build_standardized_window(self, X_sim: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convert Simulator `(1, 12, 7)` slice into standardized `(1, 12, 7)` `v2` input causally."""
        arr = np.asarray(X_sim[0], dtype=np.float64)
        g_clean = _causal_sanitize_cgm_12(arr[:, 0])

        # Warm-populate _exo_ring on first call after Simulator's 12-step warmup
        if len(self._exo_ring) == 0:
            if self.use_basal_tdd_prior:
                b0_u_hr = float(arr[0, 5]) if arr.shape[1] > 5 else None
                icr0_g_u = float(arr[0, 4]) if arr.shape[1] > 4 else None
                self._tdd_s2 = CausalTDDAdaptiveExogenousScaler.initial_s2_from_basal_prior(
                    self._ref_s2,
                    b0_u_hr,
                    icr0_g_u,
                    min_rho=self.min_rho,
                    max_rho=self.max_rho,
                )
            for k in range(11):
                mod_k = self.start_minute_of_day + float(k) * self.step_minutes
                self._exo_ring.append(self._advance_exo_from_iob_cob(float(arr[k, 1]), float(arr[k, 2]), mod_k))
                self._tick_count += 1

        mod_now = self.start_minute_of_day + float(11 + len(self.diagnostics_log)) * self.step_minutes
        self._exo_ring.append(self._advance_exo_from_iob_cob(float(arr[-1, 1]), float(arr[-1, 2]), mod_now))
        self._tick_count += 1

        raw_win = np.zeros((12, 7), dtype=np.float64)
        raw_win[:, 0] = g_clean
        for t_i, exo_vec in enumerate(self._exo_ring):
            raw_win[t_i, 1:] = exo_vec

        # Causal TDD-adaptive scaling using prior `_tdd_s2`, then update `_tdd_s2`
        rho = np.clip(np.sqrt(np.maximum(self._tdd_s2, 1e-12) / self._ref_s2), self.min_rho, self.max_rho)
        std_win = np.empty_like(raw_win)
        std_win[:, 0] = raw_win[:, 0]
        mu = np.asarray(FROZEN_OHIO_EXO_MEAN, dtype=np.float64)
        sd = np.asarray(FROZEN_OHIO_EXO_STD, dtype=np.float64)

        z_dose = (raw_win[:, 1:5] - mu[:4] * rho) / (sd[:4] * rho)
        az = np.abs(z_dose)
        knee = np.where(az <= 3.0, z_dose, np.sign(z_dose) * (3.0 + 1.5 * np.tanh((az - 3.0) / 1.5)))
        std_win[:, 1:5] = knee
        std_win[:, 5:] = (raw_win[:, 5:] - mu[4:]) / sd[4:]

        beta = 1.0 - (1.0 / 288.0)
        x_cur = raw_win[-1, 1:5]
        self._tdd_s2 = beta * self._tdd_s2 + (1.0 - beta) * (x_cur * x_cur)
        return std_win[None, :, :], rho

    def _peek_standardized_window(self, X_sim_5m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Build standardized `(1, 12, 7)` `v2` input at an intermediate sub-5m tick without mutating state."""
        arr = np.asarray(X_sim_5m[0], dtype=np.float64)
        g_clean = _causal_sanitize_cgm_12(arr[:, 0])
        raw_win = np.zeros((12, 7), dtype=np.float64)
        raw_win[:, 0] = g_clean

        mod_now = self.start_minute_of_day + float(11 + len(self.diagnostics_log)) * 5.0
        exo_now = self._peek_exo_from_iob_cob(float(arr[-1, 1]), float(arr[-1, 2]), mod_now)
        if len(self._exo_ring) >= 11:
            hist_exo = list(self._exo_ring)[-11:] + [exo_now]
        elif len(self._exo_ring) > 0:
            pad_n = 11 - len(self._exo_ring)
            hist_exo = [self._exo_ring[0]] * pad_n + list(self._exo_ring) + [exo_now]
        else:
            hist_exo = [exo_now] * 12
        for t_i, exo_vec in enumerate(hist_exo):
            raw_win[t_i, 1:] = exo_vec

        rho = np.clip(np.sqrt(np.maximum(self._tdd_s2, 1e-12) / self._ref_s2), self.min_rho, self.max_rho)
        std_win = np.empty_like(raw_win)
        std_win[:, 0] = raw_win[:, 0]
        mu = np.asarray(FROZEN_OHIO_EXO_MEAN, dtype=np.float64)
        sd = np.asarray(FROZEN_OHIO_EXO_STD, dtype=np.float64)
        z_dose = (raw_win[:, 1:5] - mu[:4] * rho) / (sd[:4] * rho)
        az = np.abs(z_dose)
        std_win[:, 1:5] = np.where(az <= 3.0, z_dose, np.sign(z_dose) * (3.0 + 1.5 * np.tanh((az - 3.0) / 1.5)))
        std_win[:, 5:] = (raw_win[:, 5:] - mu[4:]) / sd[4:]
        return std_win[None, :, :], rho

    def _eval_from_standardized(self, std_3d: np.ndarray, rho: np.ndarray, *, mutate_state: bool) -> Tuple[float, float]:
        diag = self.gated_v2.compute_gate_standardized(std_3d)
        gate_now = float(diag["gate"][0])
        g_obs_now = float(std_3d[0, -1, 0])
        cur_tick = len(self.diagnostics_log)

        horizons_steps = (3, 6, 12, 18)  # +15, +30, +60, +90 min @ 5-min ticks
        dscales = self.clean_m.delta_scales

        if mutate_state and self.online_adaptation:
            taus = np.asarray(MINI_QUANTILE_LEVELS, dtype=np.float64)
            lw_div3 = (_MINI_LEVEL_WEIGHTS / np.mean(_MINI_LEVEL_WEIGHTS)) / 3.0
            for h_i in range(4):
                pq = self._pending[h_i]
                dsc = float(dscales[h_i])
                sl = slice(3 * h_i, 3 * (h_i + 1))
                while pq and pq[0][0] <= cur_tick:
                    tgt_t, f_old, g_old, plo_old, phi_old, gate_old = pq.popleft()
                    if cur_tick != tgt_t:
                        continue
                    if gate_old >= 0.25 or gate_now >= 0.25:
                        self.fault_updates_quarantined += 1
                        continue
                    miss_lo = 1.0 if g_obs_now < plo_old else 0.0
                    miss_hi = 1.0 if g_obs_now > phi_old else 0.0
                    self._cqr_lo[h_i] = float(np.clip(self._cqr_lo[h_i] + 0.40 * (miss_lo - 0.025), -10.0, 55.0))
                    self._cqr_hi[h_i] = float(np.clip(self._cqr_hi[h_i] + 0.40 * (miss_hi - 0.075), -10.0, 75.0))

                    raw3 = self._w_cur[sl] @ f_old + self._b_cur[sl]
                    u0, u1, u2 = float(raw3[0]), float(raw3[1]), float(raw3[2])
                    sp0 = math.log1p(math.exp(-abs(u0))) + max(u0, 0.0)
                    sp2 = math.log1p(math.exp(-abs(u2))) + max(u2, 0.0)
                    sig0 = 1.0 / (1.0 + math.exp(-u0)) if u0 >= 0.0 else math.exp(u0) / (1.0 + math.exp(u0))
                    sig2 = 1.0 / (1.0 + math.exp(-u2)) if u2 >= 0.0 else math.exp(u2) / (1.0 + math.exp(u2))

                    d_pred = np.array([u1 - sp0 - 1e-3, u1, u1 + sp2 + 1e-3], dtype=np.float64)
                    d_true = (g_obs_now - g_old) / dsc
                    err = d_true - d_pred
                    grad_d = (
                        np.where(err >= 0.0, -taus * np.minimum(1.0, err / 0.02), (1.0 - taus) * np.minimum(1.0, -err / 0.02))
                        * lw_div3
                    )
                    grad_u = np.clip(
                        np.array([-grad_d[0] * sig0, grad_d[0] + grad_d[1] + grad_d[2], grad_d[2] * sig2]),
                        -1.0,
                        1.0,
                    )
                    lr_w = 0.0035 / max(1.0, 1.0 + float(f_old @ f_old))
                    lr_b = 0.60 * 0.0035
                    mu_a = 0.08
                    self._w_cur[sl] = (1.0 - lr_w * mu_a) * self._w_cur[sl] + (lr_w * mu_a) * self._w0[sl] - lr_w * grad_u[:, None] * f_old[None, :]
                    self._b_cur[sl] = (1.0 - lr_b * 0.25 * mu_a) * self._b_cur[sl] + (lr_b * 0.25 * mu_a) * self._b0[sl] - lr_b * grad_u
                    self.updates_applied += 1

        z_3d, _ = self.clean_m._prepare_3d(std_3d)
        assert self.clean_m.weights is not None
        feat_now = numpy_mini_tcn_features(
            z_3d, self.clean_m.weights, dilations=self.clean_m.dilations, depthwise_separable=self.clean_m.depthwise_separable
        )[0]

        qd_c = _raw_to_noncrossing_3q_np((feat_now @ self._w_cur.T + self._b_cur).reshape(1, 4, 3))[0]
        qc_mgdl = np.clip(g_obs_now + qd_c * dscales[:, None], 20.0, 600.0)
        lo_c = np.clip(qc_mgdl[:, 0] - self._cqr_lo, 20.0, qc_mgdl[:, 1])
        hi_c = np.clip(qc_mgdl[:, 2] + self._cqr_hi, qc_mgdl[:, 1], 600.0)

        if bool(diag["fault_branch_executed"][0]):
            qf_mgdl = self.gated_v2.fault_specialist.predict_trajectory_quantiles(std_3d)[0]
            lo_f = np.clip(qf_mgdl[:, 0] - self.gated_v2.fault_cqr_lo, 20.0, qf_mgdl[:, 1])
            hi_f = np.clip(qf_mgdl[:, 2] + self.gated_v2.fault_cqr_hi, qf_mgdl[:, 1], 600.0)
            q_fin = (1.0 - gate_now) * qc_mgdl + gate_now * qf_mgdl
            lo_fin = (1.0 - gate_now) * lo_c + gate_now * lo_f
            hi_fin = (1.0 - gate_now) * hi_c + gate_now * hi_f
        else:
            q_fin = qc_mgdl
            lo_fin = lo_c
            hi_fin = hi_c

        if mutate_state and self.online_adaptation:
            for h_i, h_st in enumerate(horizons_steps):
                self._pending[h_i].append((cur_tick + h_st, feat_now, g_obs_now, float(lo_fin[h_i]), float(hi_fin[h_i]), gate_now))

        hp_30 = float(MiniGlucoseTCNPredictor.hypo_probability_from_3quantiles(q_fin[None, 1, :], threshold_mgdl=70.0)[0])
        median_30m = float(q_fin[1, 1])
        lo_30m = float(lo_fin[1])
        if self.prediction_mode == "risk_aware" and gate_now < 0.25 and hp_30 >= 0.30:
            risk_w = min(1.0, (hp_30 - 0.30) / 0.40)
            pred_30m = float((1.0 - risk_w) * median_30m + risk_w * lo_30m)
        else:
            pred_30m = median_30m
        pi90_width_30m = float(max(4.0, hi_fin[1] - lo_30m))
        epistemic_std = float(np.clip(0.22 * pi90_width_30m / Z_90, 1.5, 19.5))

        rec = {
            "tick": cur_tick,
            "g_obs_mgdl": g_obs_now,
            "pred_30m_mgdl": pred_30m,
            "median_30m_mgdl": median_30m,
            "pi90_lo_30m_mgdl": lo_30m,
            "pi90_hi_30m_mgdl": float(hi_fin[1]),
            "median_mgdl": [float(x) for x in q_fin[:, 1].tolist()],
            "pi90_lo_mgdl": [float(x) for x in lo_fin.tolist()],
            "pi90_hi_mgdl": [float(x) for x in hi_fin.tolist()],
            "hypo_prob_30m": hp_30,
            "gate": gate_now,
            "s_pisa": float(diag["s_pisa"][0]),
            "s_rough": float(diag["s_rough"][0]),
            "s_flat": float(diag["s_flat"][0]),
            "tdd_rho_iob": float(rho[0]),
            "updates_applied": self.updates_applied,
            "fault_updates_quarantined": self.fault_updates_quarantined,
        }
        self.last_diagnostics = rec
        if mutate_state:
            self.diagnostics_log.append(rec)
        return pred_30m, epistemic_std

    def _step_forecast(self, X_sim: np.ndarray) -> Tuple[float, float]:
        if abs(self.step_minutes - 5.0) > 1e-6:
            x_5m, advance_5m = self._resample_substep_to_5m_window(X_sim)
            if advance_5m:
                std_3d, rho = self._build_standardized_window(x_5m)
                return self._eval_from_standardized(std_3d, rho, mutate_state=True)
            std_3d, rho = self._peek_standardized_window(x_5m)
            return self._eval_from_standardized(std_3d, rho, mutate_state=False)

        std_3d, rho = self._build_standardized_window(X_sim)
        return self._eval_from_standardized(std_3d, rho, mutate_state=True)

    def peek_trajectory(self, X_5m: np.ndarray) -> Dict[str, Any]:
        """Evaluate causal `v2` trajectory on a 5-min `(1, 12, 7)` window without advancing online/EMA state."""
        std_3d, rho = self._peek_standardized_window(X_5m)
        self._eval_from_standardized(std_3d, rho, mutate_state=False)
        return dict(self.last_diagnostics)

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred_30m, _ = self._step_forecast(X)
        return np.array([pred_30m], dtype=np.float64)

    def predict_trajectory(self, X: np.ndarray) -> Dict[str, Any]:
        """Run one causal `v2` forecast step and return full `[15, 30, 60, 90]m` median, `PI90`, and gate telemetry."""
        self._step_forecast(X)
        return dict(self.last_diagnostics)

    def predict_with_uncertainty(self, X: np.ndarray, n_samples: int = 30) -> Tuple[np.ndarray, np.ndarray]:
        del n_samples  # Deterministic INT8 quantile + CQR uncertainty (`0` MC sampling overhead)
        pred_30m, std_30m = self._step_forecast(X)
        return np.array([pred_30m], dtype=np.float64), np.array([std_30m], dtype=np.float64)


V2_PREDICTOR_ALIASES: Dict[str, Tuple[bool, str]] = {
    "v2": (True, "median"),
    "v2_online_int8": (True, "median"),
    "iints_v2_online_quarantined_int8": (True, "median"),
    "iints-v2-online-quarantined-int8": (True, "median"),
    "v2_physics_gated_int8": (False, "median"),
    "iints_v2_physics_gated_int8": (False, "median"),
    "iints-v2-tdd-physics-gated-int8": (False, "median"),
    "v2_risk_aware_int8": (True, "risk_aware"),
    "iints_v2_risk_aware_int8": (True, "risk_aware"),
    "iints-v2-risk-aware-int8": (True, "risk_aware"),
    "v2_pediatric_int8": (True, "median"),
    "v2_pediatric_aware_int8": (True, "median"),
    "iints_v2_pediatric_aware_int8": (True, "median"),
    "iints-v2-pediatric-aware-int8": (True, "median"),
    "v2_pediatric_ema_only_int8": (True, "median"),
    "v2_pediatric_risk_aware_int8": (True, "risk_aware"),
    "iints_v2_pediatric_risk_aware_int8": (True, "risk_aware"),
    "v3_evolved_int8": (False, "median"),
    "iints_v3_evolved_pediatric_int8": (False, "median"),
}

_V2_PEDIATRIC_ALIAS_OPTS: Dict[str, Tuple[float, bool]] = {
    "v2_pediatric_int8": (0.40, True),
    "v2_pediatric_aware_int8": (0.40, True),
    "iints_v2_pediatric_aware_int8": (0.40, True),
    "iints-v2-pediatric-aware-int8": (0.40, True),
    "v2_pediatric_ema_only_int8": (0.40, False),
    "v2_pediatric_risk_aware_int8": (0.40, True),
    "iints_v2_pediatric_risk_aware_int8": (0.40, True),
    "v3_evolved_int8": (0.40, True),
    "iints_v3_evolved_pediatric_int8": (0.15, True),
}

_V2_EVOLVED_V3_ALIASES = frozenset({"v3_evolved_int8", "iints_v3_evolved_pediatric_int8"})


def resolve_v2_predictor_spec(
    spec: Optional[Any],
    *,
    step_minutes: float = 5.0,
) -> Optional[SimulatorV2PredictorBridge]:
    """Resolve a built-in Generation `v2`/`v3` predictor alias to a fresh `SimulatorV2PredictorBridge`, or `None` if not an alias."""
    if spec is None:
        return None
    key = str(spec).strip().lower()
    if key not in V2_PREDICTOR_ALIASES:
        return None
    online, mode = V2_PREDICTOR_ALIASES[key]
    min_rho, use_prior = _V2_PEDIATRIC_ALIAS_OPTS.get(key, (1.0, False))
    gate_mode = "evolved_v3" if key in _V2_EVOLVED_V3_ALIASES else "v2"
    return SimulatorV2PredictorBridge(
        online_adaptation=online,
        prediction_mode=mode,
        gate_mode=gate_mode,
        min_rho=min_rho,
        use_basal_tdd_prior=use_prior,
        step_minutes=float(step_minutes),
    )


def _causal_pkpd_from_blind_view(blind_view: pd.DataFrame, step_minutes: float = 5.0) -> np.ndarray:
    """Construct causal `(N, 7)` physical trajectory `[cgm, iob, iact, cob, cra, sin, cos]` strictly from `blind_view`."""
    n = len(blind_view)
    if n == 0:
        return np.zeros((0, 7), dtype=np.float64)
    g_raw = blind_view["sensor_mgdl"].to_numpy(dtype=np.float64)
    mod = blind_view["minute_of_day"].to_numpy(dtype=np.float64)

    # Strictly causal LOCF on sensor glucose (`0` future lookahead even when `t=0` starts in sensor dropout)
    g_clean = np.empty(n, dtype=np.float64)
    lv = 120.0
    for i in range(n):
        v = float(g_raw[i])
        if math.isfinite(v) and 20.0 <= v <= 600.0:
            lv = v
        g_clean[i] = lv

    has_exo = "basal_u" in blind_view.columns and "bolus_u" in blind_view.columns
    basal_u = blind_view["basal_u"].to_numpy(dtype=np.float64) if has_exo else np.zeros(n, dtype=np.float64)
    bolus_u = blind_view["bolus_u"].to_numpy(dtype=np.float64) if has_exo else np.zeros(n, dtype=np.float64)
    carbs_g = (
        blind_view["carbs_announced_g"].to_numpy(dtype=np.float64)
        if "carbs_announced_g" in blind_view.columns
        else np.zeros(n, dtype=np.float64)
    )

    dt = float(step_minutes)
    tau_i = 55.0
    tau_c = 40.0
    a_i = math.exp(-dt / tau_i)
    a_c = math.exp(-dt / tau_c)
    c_iob = dt / tau_i
    c_iact = (dt / tau_i) ** 2
    c_cob = dt / tau_c
    c_cra = (dt / tau_c) ** 2

    out = np.zeros((n, 7), dtype=np.float64)
    out[:, 0] = g_clean

    ix1 = ix2 = cx1 = cx2 = 0.0
    bas_hist: List[float] = []
    for i in range(n):
        b_step = float(basal_u[i]) if math.isfinite(float(basal_u[i])) else 0.0
        if has_exo and b_step > 0.0 and (i % 12 == 0 or not bas_hist):
            bas_hist.append(b_step)
        ref_b = float(np.median(bas_hist)) if bas_hist else b_step
        u_ins = (b_step - ref_b) + (float(bolus_u[i]) if math.isfinite(float(bolus_u[i])) else 0.0)
        u_carb = float(carbs_g[i]) if math.isfinite(float(carbs_g[i])) else 0.0

        pi1, pi2 = ix1, ix2
        ix1 = a_i * pi1 + u_ins
        ix2 = a_i * (pi2 + pi1)

        pc1, pc2 = cx1, cx2
        cx1 = a_c * pc1 + u_carb
        cx2 = a_c * (pc2 + pc1)

        ang = 2.0 * math.pi * ((float(mod[i]) % 1440.0) / 1440.0)
        out[i, 1] = ix1 + c_iob * ix2
        out[i, 2] = c_iact * ix2
        out[i, 3] = cx1 + c_cob * cx2
        out[i, 4] = c_cra * cx2
        out[i, 5] = math.sin(ang)
        out[i, 6] = math.cos(ang)
    return out


def _interp_horizons(
    g0: np.ndarray,
    med4: np.ndarray,
    lo4: np.ndarray,
    hi4: np.ndarray,
    horizons_minutes: Sequence[int],
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Interpolate native `(15, 30, 60, 90)` min predictions cleanly onto any requested `sdk2` horizons (e.g. `45m`)."""
    knots = np.array([0.0, 15.0, 30.0, 60.0, 90.0], dtype=np.float64)
    med_all = np.concatenate([g0[:, None], med4], axis=1)
    lo_all = np.concatenate([g0[:, None], lo4], axis=1)
    hi_all = np.concatenate([g0[:, None], hi4], axis=1)

    res: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for h in horizons_minutes:
        hf = float(np.clip(float(h), 0.0, 90.0))
        idx_hi = int(np.searchsorted(knots, hf, side="left"))
        if idx_hi == 0:
            p, lo, hi = med_all[:, 0], lo_all[:, 0], hi_all[:, 0]
        elif knots[idx_hi] == hf:
            p, lo, hi = med_all[:, idx_hi], lo_all[:, idx_hi], hi_all[:, idx_hi]
        else:
            idx_lo = idx_hi - 1
            w = (hf - knots[idx_lo]) / (knots[idx_hi] - knots[idx_lo])
            p = (1.0 - w) * med_all[:, idx_lo] + w * med_all[:, idx_hi]
            lo = (1.0 - w) * lo_all[:, idx_lo] + w * lo_all[:, idx_hi]
            hi = (1.0 - w) * hi_all[:, idx_lo] + w * hi_all[:, idx_hi]
        p_c = np.clip(p, 20.0, 500.0)
        lo_c = np.clip(lo, 20.0, p_c)
        hi_c = np.clip(hi, p_c, 500.0)
        res[int(h)] = (p_c, lo_c, hi_c)
    return res


def _build_causal_trace_windows(
    phys: np.ndarray,
    eval_origins: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal 12-step windows for `phys`.

    Preserves exact `valid_ticks = 11..N-1` indexing when `N >= 12` and all `eval_origins >= 11`,
    and left-pads strictly from `phys[0]` (`0` future lookahead) when `N < 12` or `eval_origins < 11`.
    """
    n_all = len(phys)
    origins = np.asarray(eval_origins, dtype=int)
    if n_all == 0 or origins.size == 0:
        return np.zeros((0, 12, 7), dtype=np.float64), np.zeros(0, dtype=int), np.zeros(0, dtype=int)

    if n_all >= 12 and int(np.min(origins)) >= 11:
        valid_ticks = np.arange(11, n_all, dtype=int)
        x_all = np.stack([phys[k - 11 : k + 1] for k in valid_ticks], axis=0)
        sel = np.clip(origins - 11, 0, len(valid_ticks) - 1)
        return x_all, valid_ticks, sel

    valid_ticks = np.arange(0, n_all, dtype=int)
    wins: List[np.ndarray] = []
    for k in valid_ticks:
        if k >= 11:
            wins.append(phys[k - 11 : k + 1])
        else:
            pad = np.repeat(phys[:1], 11 - k, axis=0)
            wins.append(np.concatenate([pad, phys[: k + 1]], axis=0))
    x_all = np.stack(wins, axis=0)
    sel = np.clip(origins, 0, n_all - 1)
    return x_all, valid_ticks, sel


class V2PhysicsGatedSDK2Forecaster(GlucoseForecaster):
    """Static `3,196 B` INT8 Generation `v2` forecaster registered in `iints.sdk2`."""

    model_id = "iints_v2_physics_gated_int8"

    def __init__(self) -> None:
        self.tdd_scaler, self.gated_v2, _ = load_bundled_v2_physics_gated_forecaster()

    def predict_horizons(
        self,
        causal_history: pd.DataFrame,
        horizons_minutes: Sequence[int],
        step_minutes: float = 5.0,
    ) -> ForecastOutput:
        phys = _causal_pkpd_from_blind_view(causal_history, step_minutes=step_minutes)
        if len(phys) < 12:
            pad = np.repeat(phys[:1], 12 - len(phys), axis=0)
            win = np.concatenate([pad, phys], axis=0)[None, :, :]
        else:
            win = phys[-12:][None, :, :]
        sids = np.array(["sdk2"], dtype=object)
        ots = np.array([np.datetime64("2026-01-01T00:00:00", "ns")])
        x_std, _ = self.tdd_scaler.transform_physical_streams(win, sids, ots)
        out = self.gated_v2.predict_standardized(x_std)
        mp = _interp_horizons(win[:, -1, 0], out["quantiles_mgdl"][:, :, 1], out["lower_90"], out["upper_90"], horizons_minutes)
        return ForecastOutput(
            {h: float(mp[h][0][0]) for h in mp},
            {h: float(mp[h][1][0]) for h in mp},
            {h: float(mp[h][2][0]) for h in mp},
        )

    def predict_trace_batch_causal(
        self,
        blind_view: pd.DataFrame,
        eval_origins: np.ndarray,
        horizons_minutes: Sequence[int],
        step_minutes: float = 5.0,
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        phys = _causal_pkpd_from_blind_view(blind_view, step_minutes=step_minutes)
        X_all, valid_ticks, sel = _build_causal_trace_windows(phys, eval_origins)
        if len(valid_ticks) == 0:
            return {int(h): (np.zeros(0), np.zeros(0), np.zeros(0)) for h in horizons_minutes}
        sids = np.full(len(valid_ticks), "sdk2_trace", dtype=object)
        t0_ns = np.datetime64("2026-01-01T00:00:00", "ns")
        t_mins = blind_view["t_min"].to_numpy(dtype=np.float64)[valid_ticks]
        ots = np.array([t0_ns + np.timedelta64(int(round(tm * 60.0)), "s") for tm in t_mins])

        X_std, _ = self.tdd_scaler.transform_physical_streams(X_all, sids, ots)
        out = self.gated_v2.predict_standardized(X_std[sel])
        return _interp_horizons(
            X_std[sel, -1, 0],
            out["quantiles_mgdl"][:, :, 1],
            out["lower_90"],
            out["upper_90"],
            horizons_minutes,
        )


class V2OnlineQuarantinedSDK2Forecaster(V2PhysicsGatedSDK2Forecaster):
    """Fault-quarantined online-adapting Generation `v2` forecaster registered in `iints.sdk2`."""

    model_id = "iints_v2_online_quarantined_int8"

    def __init__(self, *, min_rho: float = 1.0, use_basal_tdd_prior: bool = False, online: bool = True) -> None:
        self.min_rho = float(min_rho)
        self.use_basal_tdd_prior = bool(use_basal_tdd_prior)
        self.online = bool(online)
        self.tdd_scaler, self.gated_v2, self.online_v2 = load_bundled_v2_physics_gated_forecaster(
            min_rho=self.min_rho
        )

    def _extract_t0_basal_prior_u_hr(self, blind_view: pd.DataFrame, step_minutes: float, max_warmup_idx: int = 12) -> Optional[float]:
        if not self.use_basal_tdd_prior or "basal_u" not in blind_view.columns or len(blind_view) == 0:
            return None
        # Strictly causal: never inspect past the earliest evaluated origin!
        cap = max(1, min(int(max_warmup_idx), len(blind_view)))
        init_slice = blind_view["basal_u"].iloc[:cap].to_numpy(dtype=np.float64)
        pos = init_slice[np.isfinite(init_slice) & (init_slice > 0.0)]
        if pos.size == 0:
            return None
        return float(np.median(pos) * (60.0 / max(0.5, float(step_minutes))))

    def predict_trace_batch_causal(
        self,
        blind_view: pd.DataFrame,
        eval_origins: np.ndarray,
        horizons_minutes: Sequence[int],
        step_minutes: float = 5.0,
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        phys = _causal_pkpd_from_blind_view(blind_view, step_minutes=step_minutes)
        X_all, valid_ticks, sel = _build_causal_trace_windows(phys, eval_origins)
        if len(valid_ticks) == 0:
            return {int(h): (np.zeros(0), np.zeros(0), np.zeros(0)) for h in horizons_minutes}
        sids = np.full(len(valid_ticks), "sdk2_trace", dtype=object)
        t0_ns = np.datetime64("2026-01-01T00:00:00", "ns")
        t_mins = blind_view["t_min"].to_numpy(dtype=np.float64)[valid_ticks]
        ots = np.array([t0_ns + np.timedelta64(int(round(tm * 60.0)), "s") for tm in t_mins])

        min_orig = int(np.min(eval_origins)) if len(eval_origins) > 0 else 12
        b0_u_hr = self._extract_t0_basal_prior_u_hr(blind_view, step_minutes, max_warmup_idx=min(12, min_orig + 1))
        priors = {"sdk2_trace": b0_u_hr} if b0_u_hr is not None else None
        X_std, _ = self.tdd_scaler.transform_physical_streams(
            X_all,
            sids,
            ots,
            subject_basal_priors_u_hr=priors,
        )
        if self.online:
            tgt_by_h = {h: ots + np.timedelta64(h, "m") for h in (15, 30, 60, 90)}
            res = self.online_v2.replay_cohort_streams(X_std, sids, ots, tgt_by_h)
            return _interp_horizons(
                X_std[sel, -1, 0],
                res["quantiles_mgdl"][sel, :, 1],
                res["lower_90"][sel],
                res["upper_90"][sel],
                horizons_minutes,
            )
        out = self.gated_v2.predict_standardized(X_std[sel])
        return _interp_horizons(
            X_std[sel, -1, 0],
            out["quantiles_mgdl"][:, :, 1],
            out["lower_90"],
            out["upper_90"],
            horizons_minutes,
        )


class V2PediatricAwareSDK2Forecaster(V2OnlineQuarantinedSDK2Forecaster):
    """Pediatric-aware (`min_rho=0.40` + causal `t=0` basal prior) `16 B` TDD-adaptive `v2` forecaster."""

    model_id = "iints_v2_pediatric_aware_int8"

    def __init__(self, *, min_rho: float = 0.40, use_basal_tdd_prior: bool = True, online: bool = True) -> None:
        super().__init__(min_rho=min_rho, use_basal_tdd_prior=use_basal_tdd_prior, online=online)
