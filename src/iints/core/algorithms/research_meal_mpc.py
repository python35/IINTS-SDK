"""Experimental meal-aware scenario MPC. Simulation/research only.

This controller does not read hidden patient compartments. It needs confirmed
delivery feedback after every proposed dose. Its finite-scenario guard is a
conditional screening rule, not a clinical safety or robust-invariance proof.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.linalg import solve_discrete_are

from iints.api.base_algorithm import AlgorithmInput, AlgorithmMetadata, InsulinAlgorithm
from iints.core.control.meal_observer import MealLinearModel, MealObserver
from iints.core.control.mpc_qp import BoxQP, solve_box_qp
from iints.core.control.insulin_history import InsulinActionLedger


@dataclass(frozen=True)
class ResearchMPCConfig:
    horizon_steps: int = 24
    max_rate_u_per_h: float = 4.0
    insulin_weight: float = 1000.0
    sensor_sd_mgdl: float = 8.0
    sensor_tau_minutes: float = 0.0
    noise_ar1_phi: float = 0.0
    history_guard_enabled: bool = False
    history_known_basal: bool = False
    history_isf_upper: float = 75.0
    history_tau_minutes: tuple[float, ...] = (40., 60., 90.)
    meal_noise_g_per_sqrt_min: float = .4
    guard_floor_mgdl: float = 80.0
    guard_steps: int = 96
    uncertainty_sigma: float = 2.0
    innovation_limit_sigma: float = 6.0
    kkt_tolerance: float = 1e-5
    solver_iterations: int = 2000
    scenarios: tuple[tuple[float, float], ...] = ((.8, 1.2), (1., 1.), (1.2, .8))
    enable_iints_v2_fault_shield: bool = False
    pisa_quarantine_steps: int = 7

    def __post_init__(self):
        for field in ("horizon_steps", "guard_steps", "solver_iterations", "pisa_quarantine_steps"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        for field in ("max_rate_u_per_h", "insulin_weight", "sensor_sd_mgdl",
                      "guard_floor_mgdl", "innovation_limit_sigma", "kkt_tolerance"):
            if not np.isfinite(getattr(self, field)) or getattr(self, field) <= 0:
                raise ValueError(f"{field} must be finite and positive")
        if not np.isfinite(self.uncertainty_sigma) or self.uncertainty_sigma < 0:
            raise ValueError("uncertainty_sigma must be finite and nonnegative")
        if not np.isfinite(self.sensor_tau_minutes) or self.sensor_tau_minutes < 0:
            raise ValueError("sensor_tau_minutes must be finite and nonnegative")
        if not np.isfinite(self.noise_ar1_phi) or not 0 <= self.noise_ar1_phi < 1:
            raise ValueError("noise_ar1_phi must be in [0, 1)")
        if not self.scenarios or not all(np.isfinite(s) and s > 0 and np.isfinite(a) and a > 0
                                         for s, a in self.scenarios):
            raise ValueError("scenarios must contain positive finite multipliers")
        if not isinstance(self.history_guard_enabled, bool) or not isinstance(self.history_known_basal, bool):
            raise ValueError('History switches must be boolean')
        if not isinstance(self.enable_iints_v2_fault_shield, bool):
            raise ValueError('enable_iints_v2_fault_shield must be boolean')
        if not np.isfinite(self.history_isf_upper) or self.history_isf_upper <= 0:
            raise ValueError('history_isf_upper must be finite and positive')
        InsulinActionLedger(0., self.history_tau_minutes)


class ResearchMealMPC(InsulinAlgorithm):
    def __init__(self, model: MealLinearModel, config: ResearchMPCConfig | None = None):
        super().__init__()
        self.model, self.config = model, config or ResearchMPCConfig()
        if not 0 <= model.basal_u_per_h < self.config.max_rate_u_per_h:
            raise ValueError("The configured maximum must exceed the model basal rate")
        self.set_algorithm_metadata(AlgorithmMetadata(
            name="Research meal-aware scenario MPC", algorithm_type="model_based",
            description="Experimental CGM-only estimator, transient meals, delivery feedback and conditional guard"))
        self.reset()

    def reset(self):
        super().reset()
        self.observer = MealObserver(self.model, sensor_sd=self.config.sensor_sd_mgdl,
                                     meal_noise_g_per_sqrt_min=self.config.meal_noise_g_per_sqrt_min,
                                     sensor_tau_minutes=self.config.sensor_tau_minutes,
                                     noise_ar1_phi=self.config.noise_ar1_phi)
        self._last_time = None
        self._previous_dt = None
        self._receipt = None
        self._waiting = False
        self._proposal = 0.0
        self._warm_start = None
        self._history_origin = None
        self.delivery_history = InsulinActionLedger(self.model.basal_u_per_h,
            self.config.history_tau_minutes, known_basal_history=self.config.history_known_basal)
        self._v2_bridge: Any = None
        self._v2_obs_ring: list[list[float]] = []
        self._post_pisa_steps_left: int = 0
        self.telemetry: dict[str, Any] = {}

    def _eval_v2_shield(
        self,
        cgm_mgdl: float,
        iob_u: float,
        cob_g: float,
        dt: float,
        now_min: float,
    ) -> dict[str, Any]:
        from iints.forecasting.sdk_bridge import SimulatorV2PredictorBridge

        if self._v2_bridge is None:
            self._v2_bridge = SimulatorV2PredictorBridge(
                step_minutes=5.0,
                online_adaptation=False,
                min_rho=0.40,
                use_basal_tdd_prior=True,
            )
        prev_g = float(self._v2_obs_ring[-1][0]) if self._v2_obs_ring else cgm_mgdl
        vel = (cgm_mgdl - prev_g) / max(0.5, dt)
        isf_est = abs(float(self.model.C[0]) * 30.0) if abs(float(self.model.C[0])) > 1e-6 else 50.0
        obs_row = [cgm_mgdl, max(0.0, iob_u), max(0.0, cob_g), isf_est, 10.0, float(self.model.basal_u_per_h), vel]
        self._v2_obs_ring.append(obs_row)
        if len(self._v2_obs_ring) > 12:
            self._v2_obs_ring = self._v2_obs_ring[-12:]
        pad_rows = (
            [self._v2_obs_ring[0]] * (12 - len(self._v2_obs_ring)) + self._v2_obs_ring
            if len(self._v2_obs_ring) < 12
            else self._v2_obs_ring
        )
        x_v2 = np.asarray(pad_rows, dtype=np.float64)[None, :, :]
        diag = self._v2_bridge.predict_trajectory(x_v2)
        delta_5m = cgm_mgdl - float(pad_rows[-2][0])
        drop_20m = cgm_mgdl - float(pad_rows[-5][0])
        return {
            "gate": float(diag["gate"]),
            "pred_30m": float(diag["median_30m_mgdl"]),
            "pred_60m": float(diag["median_mgdl"][2]),
            "pi90_lo_30m": float(diag["pi90_lo_30m_mgdl"]),
            "hypo_prob_30m": float(diag["hypo_prob_30m"]),
            "delta_5m": float(delta_5m),
            "drop_20m": float(drop_20m),
        }

    @lru_cache(maxsize=32)
    def _design(self, minutes: float):
        model, cfg, N = self.model, self.config, self.config.horizon_steps
        designs = []
        for sensitivity, absorption in cfg.scenarios:
            A, B = model.discretise(minutes, sensitivity=sensitivity, absorption=absorption)
            free = np.array([model.C @ np.linalg.matrix_power(A, k + 1) for k in range(N)])
            impulse = np.array([model.C @ np.linalg.matrix_power(A, k) @ B for k in range(N)])
            gamma = np.zeros((N, N))
            terminal = np.empty((10, N))
            for j in range(N):
                gamma[j:, j] = impulse[:N-j]
                terminal[:, j] = np.linalg.matrix_power(A, N-1-j) @ B
            # The two unactuated meal modes are stable (no integrating disturbance).
            P = solve_discrete_are(A, B[:, None], np.outer(model.C, model.C),
                                   np.array([[cfg.insulin_weight]]))
            designs.append((A, B, free, gamma, np.linalg.matrix_power(A, N), terminal, P))
        return designs

    def _problem(self, minutes: float) -> BoxQP:
        N, cfg = self.config.horizon_steps, self.config
        H, f = np.zeros((N, N)), np.zeros(N)
        for A, B, free, gamma, terminal_free, terminal, P in self._design(minutes):
            H += 2 * (gamma.T @ gamma + terminal.T @ P @ terminal)
            f += 2 * (gamma.T @ free @ self.observer.x[:10]
                      + terminal.T @ P @ terminal_free @ self.observer.x[:10])
        H /= len(cfg.scenarios)
        f /= len(cfg.scenarios)
        H += 2 * cfg.insulin_weight * np.eye(N)
        basal = self.model.basal_u_per_h
        return BoxQP((H + H.T) / 2, f, np.full(N, -basal),
                     np.full(N, cfg.max_rate_u_per_h - basal))

    def _guard(self, proposed_rate: float, minutes: float) -> tuple[float, float, bool]:
        """First-dose headroom with zero subsequent delivery, for the named scenarios.

        If even pump-off crosses the floor, report it; stopping cannot remove
        active insulin. Unknown disturbances outside these scenarios are unbounded.
        """
        cap, lowest, unavoidable = self.config.max_rate_u_per_h, float('inf'), False
        for A, B, *_ in self._design(minutes):
            x, P, effect = self.observer.x[:10].copy(), self.observer.P[:10, :10].copy(), B.copy()
            for step in range(self.config.guard_steps):
                x = A @ x - B * self.model.basal_u_per_h
                # Conditional forecast: propagate current estimation covariance.
                # Future unknown disturbances are not bounded by this guard;
                # injecting a Gaussian meal process here would also invent
                # hypothetical negative future meals, not a defensible bound.
                P = A @ P @ A.T
                lower = float(self.model.glucose_mgdl + self.model.C @ x
                              - self.config.uncertainty_sigma * np.sqrt(max(0., self.model.C @ P @ self.model.C)))
                lowest = min(lowest, lower)
                coefficient = float(self.model.C @ effect)
                if lower < self.config.guard_floor_mgdl:
                    unavoidable = True
                if coefficient < -1e-10:
                    cap = min(cap, max(0., (lower - self.config.guard_floor_mgdl) / -coefficient))
                effect = A @ effect
        if unavoidable:
            cap = 0.0
        return max(0., min(proposed_rate, cap)), lowest, unavoidable

    def _result(self, units: float, reason: str) -> dict[str, Any]:
        self._proposal = float(units)
        self.telemetry["reason"] = reason
        self._log_reason(reason, "control", units)
        basal = min(units, self.model.basal_u_per_h * self._previous_dt / 60)
        result = {"total_insulin_delivered": units, "basal_insulin": basal,
                "bolus_insulin": units - basal, "correction_bolus": units - basal,
                "meal_bolus": 0.0, "research_telemetry": dict(self.telemetry)}
        if self.config.history_guard_enabled:
            result['delivery_ceiling_units'] = float(self.telemetry.get('history_budget_units', 0.))
        return result

    def predict_insulin(self, data: AlgorithmInput) -> dict[str, Any]:
        self.why_log = []
        dt, now = float(data.time_step), float(data.current_time)
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(now) or now < 0:
            raise ValueError("A positive finite interval and finite timestamp are required")
        first_observation = self._last_time is None
        if first_observation:
            self._history_origin = now
        if not first_observation:
            if self._waiting or self._receipt is None:
                raise RuntimeError("Confirmed delivery feedback is required before the next observation")
            if not np.isclose(now, self._last_time + self._previous_dt, rtol=0, atol=1e-7):
                raise ValueError("Observations must follow the confirmed interval timeline")
            self.observer.predict(self._receipt, self._previous_dt)
        self._last_time, self._previous_dt = now, dt
        self._waiting, self._receipt = True, None
        self.telemetry = {"research_only": True, "kkt_residual": None}
        if not np.isfinite(data.current_glucose) or data.current_glucose <= 0:
            return self._result(0., "invalid_cgm_suspend")
        if not np.isfinite(data.carb_intake) or data.carb_intake < 0:
            return self._result(0., "invalid_meal_input_suspend")
        prot_g = float(getattr(data, "protein_intake", 0.0) or 0.0)
        fat_g = float(getattr(data, "fat_intake", 0.0) or 0.0)
        if not np.isfinite(prot_g) or prot_g < 0 or not np.isfinite(fat_g) or fat_g < 0:
            return self._result(0., "invalid_meal_input_suspend")
        if first_observation:
            self.observer.x[0] = (float(data.current_glucose) - self.model.glucose_mgdl) / self.model.C[0]
            if self.observer.sensor_index is not None:
                self.observer.x[self.observer.sensor_index] = float(data.current_glucose) - self.model.glucose_mgdl

        v2_info: dict[str, Any] | None = None
        pisa_compression_active = False
        post_pisa_rebound_active = False
        g_obs = float(data.current_glucose)

        if self.config.enable_iints_v2_fault_shield:
            iob_est = max(
                0.0,
                float(self.observer.x[2] * self.model.scales[2] + self.observer.x[3] * self.model.scales[3]) / 1000.0,
            )
            cob_est = max(0.0, float(self.observer.x[8:10].sum() * 60.0) + float(data.carb_intake))
            v2_info = self._eval_v2_shield(g_obs, iob_est, cob_est, dt, now)
            pisa_compression_active = bool(
                v2_info["gate"] >= 0.25
                and (v2_info["delta_5m"] <= -7.5 or v2_info["drop_20m"] <= -12.0)
                and (v2_info["pred_30m"] - g_obs) >= 8.0
                and v2_info["pred_30m"] >= self.config.guard_floor_mgdl
                and v2_info["hypo_prob_30m"] < 0.30
                and g_obs >= 54.0
                and iob_est <= 0.8
            )
            if pisa_compression_active:
                self._post_pisa_steps_left = max(self._post_pisa_steps_left, self.config.pisa_quarantine_steps)
                self.observer.announce_meal(float(data.carb_intake), protein_grams=prot_g, fat_grams=fat_g)
                self.telemetry.update(
                    innovation_mgdl=0.0,
                    normalized_innovation=0.0,
                    innovation_quarantined=True,
                    estimated_blood_glucose_mgdl=float(self.model.glucose_mgdl + self.model.C @ self.observer.x[:10]),
                    latent_meal_g=float(self.observer.x[8:10].sum() * 60),
                    iints_v2_shield={**v2_info, "pisa_compression_active": True, "post_pisa_rebound_active": False},
                )
                return self._result(self.model.basal_u_per_h * dt / 60.0, "v2_pisa_compression_basal_hold")

            if self._post_pisa_steps_left > 0 and float(data.carb_intake) <= 0.0 and v2_info["delta_5m"] >= 8.0:
                post_pisa_rebound_active = True

        meal_before = self.observer.x[8:10].copy()
        accepted = self.observer.observe(
            g_obs,
            max_innovation_sigma=self.config.innovation_limit_sigma,
        )
        if post_pisa_rebound_active:
            # Prevent post-compression CGM rebound from hallucinating latent unannounced meals in x[8:10]
            self.observer.x[8:10] = np.minimum(self.observer.x[8:10], np.maximum(0.0, meal_before))

        self.observer.announce_meal(float(data.carb_intake), protein_grams=prot_g, fat_grams=fat_g)
        if self._post_pisa_steps_left > 0:
            self._post_pisa_steps_left -= 1

        self.telemetry.update(innovation_mgdl=self.observer.innovation,
                              normalized_innovation=self.observer.normalized_innovation,
                              innovation_quarantined=not accepted,
                              estimated_blood_glucose_mgdl=float(self.model.glucose_mgdl + self.model.C @ self.observer.x[:10]),
                              latent_meal_g=float(self.observer.x[8:10].sum() * 60))
        if v2_info is not None:
            self.telemetry["iints_v2_shield"] = {
                **v2_info,
                "pisa_compression_active": False,
                "post_pisa_rebound_active": post_pisa_rebound_active,
            }
        if self.config.history_guard_enabled and not self.delivery_history.known_history:
            self.telemetry['history_known'] = False
            return self._result(0., 'unknown_insulin_history_suspend')
        if data.current_glucose < self.config.guard_floor_mgdl:
            return self._result(0., "low_cgm_suspend")
        if abs(self.observer.normalized_innovation) > self.config.innovation_limit_sigma:
            if post_pisa_rebound_active:
                return self._result(self.model.basal_u_per_h * dt / 60.0, "v2_post_pisa_rebound_quarantine")
            return self._result(0., "model_mismatch_suspend")
        problem = self._problem(dt)
        solution = solve_box_qp(problem, tolerance=1e-10,
                                max_iterations=self.config.solver_iterations,
                                warm_start=self._warm_start)
        self.telemetry["kkt_residual"] = solution.kkt_residual
        if not np.isfinite(solution.kkt_residual) or solution.kkt_residual > self.config.kkt_tolerance:
            return self._result(0., "optimizer_not_certified_suspend")
        self._warm_start = np.r_[solution.inputs[1:], solution.inputs[-1]]
        proposed = float(solution.inputs[0] + self.model.basal_u_per_h)
        if post_pisa_rebound_active and proposed > self.model.basal_u_per_h:
            proposed = float(self.model.basal_u_per_h)
        rate, lower, unavoidable = self._guard(proposed, dt)
        self.telemetry.update(proposed_rate_u_per_h=proposed, approved_rate_u_per_h=rate,
                              pump_off_lower_mgdl=lower, pump_off_floor_crossing=unavoidable,
                              optimizer_certificate_scope="pre_guard_plan_only")
        units = rate * dt / 60
        if post_pisa_rebound_active:
            reason = "v2_post_pisa_rebound_quarantine"
        else:
            reason = 'guard_reduced' if rate < proposed - 1e-9 else 'mpc'
        if self.config.history_guard_enabled:
            lower = min(float(data.current_glucose), self.telemetry['estimated_blood_glucose_mgdl'])
            lower -= self.config.uncertainty_sigma * self.config.sensor_sd_mgdl
            screened, details = self.delivery_history.screen(units, lower,
                isf_upper=self.config.history_isf_upper, floor_mgdl=self.config.guard_floor_mgdl)
            self.telemetry.update(details, pre_history_units=units, history_glucose_lower_mgdl=lower)
            if screened < units - 1e-12:
                reason = 'history_budget_reduced'
            units = screened
            self.telemetry['approved_rate_u_per_h'] = units * 60 / dt
        return self._result(units, reason)

    def record_delivery(self, delivered_units: float, time_step: float) -> None:
        if not self._waiting or not np.isclose(time_step, self._previous_dt, rtol=0, atol=1e-9):
            raise ValueError("Delivery must correspond to exactly one proposed interval")
        if not np.isfinite(delivered_units) or delivered_units < 0:
            raise ValueError("Delivery must be finite and nonnegative")
        self.telemetry["delivered_exceeded_proposal"] = bool(delivered_units > self._proposal + 1e-9)
        self.delivery_history.record_interval(float(delivered_units), float(time_step))
        self._receipt, self._waiting = float(delivered_units), False

    def get_state(self) -> dict[str, Any]:
        return {"schema": "research_meal_mpc_v3", "model": self.model.fingerprint(),
                "delivery_history": self.delivery_history.get_state(),
                "history_origin": self._history_origin,
                "config": asdict(self.config), "x": self.observer.x.tolist(),
                "P": self.observer.P.tolist(), "last_time": self._last_time,
                "previous_dt": self._previous_dt, "receipt": self._receipt,
                "waiting": self._waiting, "proposal": self._proposal,
                "warm_start": None if self._warm_start is None else self._warm_start.tolist()}

    def set_state(self, state: dict[str, Any]):
        import json
        if (state.get("schema") != "research_meal_mpc_v3" or state.get("model") != self.model.fingerprint()
                or json.dumps(state.get("config"), sort_keys=True) != json.dumps(asdict(self.config), sort_keys=True)):
            raise ValueError("Snapshot model/configuration does not match")
        x, P = np.asarray(state["x"], float), np.asarray(state["P"], float)
        n = len(self.observer.x)
        if x.shape != (n,) or P.shape != (n, n) or not np.isfinite(x).all() or not np.isfinite(P).all():
            raise ValueError("Invalid observer snapshot")
        if not np.allclose(P, P.T) or np.linalg.eigvalsh(P).min() < -1e-9:
            raise ValueError("Invalid covariance")
        last, dt, receipt = state["last_time"], state["previous_dt"], state["receipt"]
        proposal, waiting = state["proposal"], state["waiting"]
        if not isinstance(waiting, bool) or not np.isfinite(proposal) or proposal < 0:
            raise ValueError("Invalid delivery snapshot")
        if last is None:
            if dt is not None or receipt is not None or waiting:
                raise ValueError("Invalid initial timeline")
        elif (not np.isfinite(last) or last < 0 or dt is None or not np.isfinite(dt) or dt <= 0
              or (waiting and receipt is not None) or (not waiting and receipt is None)):
            raise ValueError("Invalid snapshot timeline")
        if receipt is not None and (not np.isfinite(receipt) or receipt < 0):
            raise ValueError("Invalid delivery receipt")
        warm = None if state["warm_start"] is None else np.asarray(state["warm_start"], float)
        if warm is not None and (warm.shape != (self.config.horizon_steps,) or not np.isfinite(warm).all()):
            raise ValueError("Invalid optimizer warm start")
        history = InsulinActionLedger(self.model.basal_u_per_h, self.config.history_tau_minutes)
        history.set_state(state['delivery_history'])
        expected_elapsed = 0. if last is None else last + (0 if waiting else dt)
        # The first timestamp can be nonzero; compare elapsed intervals instead
        # of assuming a wall-clock origin of zero (validated below via origin).
        origin = state.get('history_origin')
        if last is not None and (origin is None or not np.isfinite(origin) or origin < 0 or origin > last):
            raise ValueError('Invalid history origin')
        if not np.isclose(history.elapsed_minutes, expected_elapsed - (origin or 0), atol=1e-7, rtol=0):
            raise ValueError('History does not match the receipt timeline')
        self.reset()
        self.observer.x, self.observer.P = x.copy(), P.copy()
        self._last_time, self._previous_dt = state["last_time"], state["previous_dt"]
        self._receipt, self._waiting, self._proposal = state["receipt"], state["waiting"], state["proposal"]
        self._warm_start = None if warm is None else warm.copy()
        self.delivery_history = history
        self._history_origin = origin
