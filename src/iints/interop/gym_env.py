"""OpenAI `Gymnasium`-Compatible Closed-Loop T1D Control & RL Environment (`IINTSClosedLoopGymEnv`).

Provides the universal `reset(seed=..., options=...) -> (obs, info)` and
`step(action) -> (obs, reward, terminated, truncated, info)` interface across:
- `simglucose`: all 30 UVA/Padova Dalla Man 2008 virtual patients (`child#001..#010`,
  `adolescent#001..#010`, `adult#001..#010`),
- `hovorka`: 19-state nonlinear Hovorka T1D model,
- `bergman`: Bergman Minimal Model ODE.

Includes Magni et al. (J Diabetes Sci Technol 2007) asymmetric glycemic risk reward,
realistic CGM sensor noise/dropout/PISA compression faults, and optional `3,196 B`
`IINTS v2` INT8 trajectory & `PI90` uncertainty augmentation in the observation vector.

Safety Boundary: `CLINICAL_USE = False`, `MEDICAL_DEVICE = False`. In-silico research only.
"""

from __future__ import annotations

from collections import deque
import math
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from iints.core.patient.patient_factory import (
    BERGMAN_AVAILABLE,
    HOVORKA_AVAILABLE,
    SIMGLUCOSE_AVAILABLE,
    PatientFactory,
    SimglucosePatientWrapper,
)
from iints.forecasting.sdk_bridge import SimulatorV2PredictorBridge

try:
    import gymnasium as gym
    from gymnasium import spaces

    GYMNASIUM_AVAILABLE = True
except ImportError:  # pragma: no cover - graceful fallback when gymnasium not installed
    gym = None  # type: ignore[assignment]
    spaces = None  # type: ignore[assignment]
    GYMNASIUM_AVAILABLE = False

if TYPE_CHECKING:
    class _BaseEnv:
        action_space: Any
        observation_space: Any

        def reset(
            self,
            *,
            seed: Optional[int] = None,
            options: Optional[Dict[str, Any]] = None,
        ) -> Any:
            return None
elif GYMNASIUM_AVAILABLE:
    _BaseEnv = gym.Env
else:
    class _BaseEnv:
        action_space: Any
        observation_space: Any

        def reset(
            self,
            *,
            seed: Optional[int] = None,
            options: Optional[Dict[str, Any]] = None,
        ) -> Any:
            return None

__all__ = [
    "CLINICAL_USE",
    "MEDICAL_DEVICE",
    "GYMNASIUM_AVAILABLE",
    "magni_glycemic_risk",
    "IINTSClosedLoopGymEnv",
]

CLINICAL_USE: bool = False
MEDICAL_DEVICE: bool = False


def magni_glycemic_risk(glucose_mgdl: float) -> float:
    """Magni et al. (2007) asymmetric glycemic risk index (penalizes hypo steeper than hyper)."""
    g = max(20.0, min(600.0, float(glucose_mgdl)))
    f_g = 3.5506 * ((math.log(g) ** 0.8353) - 3.7932)
    return float(10.0 * (f_g * f_g))


class IINTSClosedLoopGymEnv(_BaseEnv):
    """Standard `Gymnasium` closed-loop T1D environment backed by `IINTS` + `simglucose`."""

    metadata: Dict[str, List[str]] = {"render_modes": []}

    def __init__(
        self,
        *,
        patient_backend: Literal["simglucose", "hovorka", "bergman"] = "hovorka",
        patient_id: str = "adult#001",
        step_minutes: int = 5,
        episode_hours: float = 24.0,
        include_v2_forecast: bool = True,
        sensor_noise_sd_mgdl: float = 4.5,
        pisa_at_step: Optional[int] = None,
        pisa_duration_steps: int = 5,
        pisa_drop_mgdl: float = 35.0,
        meal_schedule: Optional[Sequence[Tuple[int, float]]] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.patient_backend = patient_backend
        self.patient_id = patient_id
        self.step_minutes = int(step_minutes)
        self.max_steps = int(round((episode_hours * 60.0) / self.step_minutes))
        self.include_v2_forecast = bool(include_v2_forecast)
        self.sensor_noise_sd_mgdl = float(sensor_noise_sd_mgdl)
        self.pisa_at_step = pisa_at_step
        self.pisa_duration_steps = int(pisa_duration_steps)
        self.pisa_drop_mgdl = float(pisa_drop_mgdl)
        self.default_seed = int(seed)
        # Default 3-meal 24h schedule (step_index, carbs_g) starting at 06:00
        self.meal_schedule: Dict[int, float] = dict(
            meal_schedule
            if meal_schedule is not None
            else [(24, 45.0), (84, 70.0), (156, 65.0)]
        )

        # Action: insulin delivery rate multiplier `[0.0, 6.0] * basal_rate_u_hr` (1D continuous Box)
        obs_dim = 8 if self.include_v2_forecast else 4
        if GYMNASIUM_AVAILABLE and spaces is not None:
            self.action_space = spaces.Box(
                low=np.array([0.0], dtype=np.float32),
                high=np.array([6.0], dtype=np.float32),
                dtype=np.float32,
            )
            self.observation_space = spaces.Box(
                low=np.array([0.0, -50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0][:obs_dim], dtype=np.float32),
                high=np.array([650.0, 50.0, 50.0, 300.0, 650.0, 650.0, 650.0, 1.0][:obs_dim], dtype=np.float32),
                dtype=np.float32,
            )
        self._rng = np.random.default_rng(self.default_seed)
        self._v2_bridge: Optional[SimulatorV2PredictorBridge] = (
            SimulatorV2PredictorBridge(online_adaptation=True, step_minutes=float(self.step_minutes))
            if self.include_v2_forecast
            else None
        )
        self._win_buf: Deque[List[float]] = deque(maxlen=12)
        self._patient: Any = None
        self._step_idx: int = 0
        self._last_valid_cgm: float = 120.0
        self._basal_u_hr: float = 0.9
        self._isf: float = 45.0
        self._icr: float = 10.0

    def _build_patient(self) -> None:
        if self.patient_backend == "simglucose":
            if not SIMGLUCOSE_AVAILABLE:
                raise ImportError("simglucose is required for patient_backend='simglucose'")
            pt = SimglucosePatientWrapper.from_uva_padova_profile(self.patient_id)
            self._patient = pt
            self._basal_u_hr = float(pt.basal_insulin_rate)
            self._isf = float(pt.insulin_sensitivity)
            self._icr = float(pt.carb_factor)
        elif self.patient_backend == "hovorka":
            if not HOVORKA_AVAILABLE:
                raise ImportError("Hovorka model unavailable")
            pt = PatientFactory.create_patient("hovorka", initial_glucose=130.0, basal_insulin_rate=0.95)
            self._patient = pt
            self._basal_u_hr = 0.95
            self._isf = 45.0
            self._icr = 10.0
        elif self.patient_backend == "bergman":
            if not BERGMAN_AVAILABLE:
                raise ImportError("Bergman model unavailable")
            pt = PatientFactory.create_patient("bergman", initial_glucose=125.0, basal_insulin_rate=0.90)
            self._patient = pt
            self._basal_u_hr = 0.90
            self._isf = 48.0
            self._icr = 10.0
        else:
            raise ValueError(f"Unsupported patient_backend: {self.patient_backend}")

    def _sample_cgm(self, true_bg: float) -> Tuple[float, bool]:
        noise = float(self._rng.normal(0.0, self.sensor_noise_sd_mgdl)) if self.sensor_noise_sd_mgdl > 0 else 0.0
        pisa_active = bool(
            self.pisa_at_step is not None
            and self.pisa_at_step <= self._step_idx < (self.pisa_at_step + self.pisa_duration_steps)
        )
        pisa_shift = -self.pisa_drop_mgdl if pisa_active else 0.0
        cgm = float(np.clip(true_bg + noise + pisa_shift, 25.0, 600.0))
        return cgm, pisa_active

    def _make_obs(self, cgm: float, prev_cgm: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        trend = float(np.clip((cgm - prev_cgm) / max(0.5, float(self.step_minutes)), -50.0, 50.0))
        raw_iob = float(getattr(self._patient, "insulin_on_board", 0.0))
        raw_cob = float(getattr(self._patient, "carbs_on_board", 0.0))
        iob = float(np.clip(raw_iob if math.isfinite(raw_iob) else 0.0, 0.0, 50.0))
        cob = float(np.clip(raw_cob if math.isfinite(raw_cob) else 0.0, 0.0, 300.0))
        cgm_b = float(np.clip(cgm, 0.0, 650.0))
        if not self.include_v2_forecast or self._v2_bridge is None:
            obs = np.array([cgm_b, trend, iob, cob], dtype=np.float32)
            return obs, {}

        row7 = [cgm_b, iob, cob, self._isf, self._icr, self._basal_u_hr, trend]
        if not self._win_buf:
            for _ in range(11):
                self._win_buf.append(list(row7))
        self._win_buf.append(row7)
        x_sim = np.asarray([list(self._win_buf)], dtype=np.float64)
        traj = self._v2_bridge.predict_trajectory(x_sim)
        pred30 = float(np.clip(traj["median_mgdl"][1], 0.0, 650.0))
        lo30 = float(np.clip(traj["pi90_lo_mgdl"][1], 0.0, 650.0))
        hi30 = float(np.clip(traj["pi90_hi_mgdl"][1], 0.0, 650.0))
        gate = float(np.clip(traj["gate"], 0.0, 1.0))
        obs = np.array([cgm_b, trend, iob, cob, pred30, lo30, hi30, gate], dtype=np.float32)
        return obs, traj

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if GYMNASIUM_AVAILABLE:
            super().reset(seed=seed)
        eff_seed = self.default_seed if seed is None else int(seed)
        self._rng = np.random.default_rng(eff_seed)
        self._step_idx = 0
        self._win_buf.clear()
        if self._v2_bridge is not None:
            self._v2_bridge.reset()
        self._build_patient()
        true_bg = float(self._patient.get_current_glucose())
        cgm, pisa = self._sample_cgm(true_bg)
        self._last_valid_cgm = cgm
        obs, v2_info = self._make_obs(cgm, cgm)
        info = {
            "step": 0,
            "true_glucose_mgdl": true_bg,
            "cgm_glucose_mgdl": cgm,
            "pisa_fault_active": pisa,
            "basal_rate_u_per_hr": self._basal_u_hr,
            "v2_forecast": v2_info,
            "clinical_use": False,
            "medical_device": False,
        }
        return obs, info

    def step(
        self,
        action: Any,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self._patient is None:
            raise RuntimeError("Call env.reset() before env.step()")
        act_arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if act_arr.size < 1 or not np.all(np.isfinite(act_arr)):
            raise ValueError(f"Action must be non-empty and finite, got {action!r}")
        basal_mult = float(np.clip(act_arr[0], 0.0, 6.0))
        carbs_g = float(self.meal_schedule.get(self._step_idx, 0.0))
        # Optional meal bolus in 2nd action dimension if supplied, else basal-multiplier control
        extra_bolus_u = float(np.clip(act_arr[1], 0.0, 10.0)) if act_arr.size >= 2 else 0.0
        delivered_u = basal_mult * self._basal_u_hr * (self.step_minutes / 60.0) + extra_bolus_u

        true_bg = float(
            self._patient.update(
                self.step_minutes,
                delivered_u,
                carb_intake=carbs_g,
                current_time=float(self._step_idx * self.step_minutes),
            )
        )
        self._step_idx += 1
        prev_cgm = self._last_valid_cgm
        cgm, pisa = self._sample_cgm(true_bg)
        self._last_valid_cgm = cgm
        obs, v2_info = self._make_obs(cgm, prev_cgm)

        risk = magni_glycemic_risk(true_bg)
        smooth_pen = 0.05 * ((basal_mult - 1.0) ** 2)
        reward = float(-risk - smooth_pen)

        terminated = bool(true_bg < 28.0 or true_bg > 580.0)
        truncated = bool(self._step_idx >= self.max_steps)
        if terminated and true_bg < 28.0:
            reward -= 200.0

        info = {
            "step": self._step_idx,
            "true_glucose_mgdl": true_bg,
            "cgm_glucose_mgdl": cgm,
            "delivered_insulin_u": delivered_u,
            "carbs_g": carbs_g,
            "magni_risk": risk,
            "pisa_fault_active": pisa,
            "v2_forecast": v2_info,
            "clinical_use": False,
            "medical_device": False,
        }
        return obs, reward, terminated, truncated, info
