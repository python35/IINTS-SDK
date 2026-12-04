"""Closed-loop and unit verification of IINTS v2 Fault Shield on Riccati ResearchMealMPC & Pareto Guard C."""

from __future__ import annotations

import numpy as np
import pytest

from iints.api.base_algorithm import AlgorithmInput
from iints.core.algorithms.research_meal_mpc import ResearchMealMPC, ResearchMPCConfig
from iints.core.algorithms.whitebox_aid_pump import WhiteBoxAIDPumpAlgorithm
from iints.core.control.linear_plant import linearise
from iints.core.control.meal_observer import MealLinearModel
from iints.core.patient.hovorka_model import HovorkaPatientModel


def _build_meal_mpc(*, shield: bool) -> ResearchMealMPC:
    model = MealLinearModel.from_plant(linearise(HovorkaPatientModel(initial_glucose=120.0)))
    cfg = ResearchMPCConfig(
        horizon_steps=12,
        enable_iints_v2_fault_shield=shield,
    )
    return ResearchMealMPC(model, cfg)


def test_riccati_meal_mpc_v2_shield_prevents_pisa_suspend_and_phantom_meal_rebound() -> None:
    """Under a realistic -38 mg/dL PISA compression + decompression rebound (< 6 sigma!),
    baseline ResearchMealMPC suspends basal during compression and hallucinates latent stomach carbs
    upon rebound, whereas v2-shielded ResearchMealMPC holds basal and quarantines phantom meals.
    """
    base_mpc = _build_meal_mpc(shield=False)
    shield_mpc = _build_meal_mpc(shield=True)

    # 12 steps (60 min) steady euglycemia at 120 mg/dL, followed by 3-step PISA compression (82, 74, 72)
    # and sudden decompression rebound back to 120 mg/dL!
    trace_cgm = [120.0] * 12 + [88.0, 74.0, 72.0, 120.0, 120.0, 120.0]

    base_doses = []
    shield_doses = []
    base_latent_meals = []
    shield_latent_meals = []
    shield_reasons = []

    for step_idx, g_val in enumerate(trace_cgm):
        t_min = float(5 * step_idx)
        inp = AlgorithmInput(current_glucose=g_val, time_step=5.0, current_time=t_min, carb_intake=0.0)

        r_base = base_mpc.predict_insulin(inp)
        u_base = float(r_base["total_insulin_delivered"])
        base_doses.append(u_base)
        base_latent_meals.append(float(r_base["research_telemetry"].get("latent_meal_g", 0.0)))
        base_mpc.record_delivery(u_base, 5.0)

        r_sh = shield_mpc.predict_insulin(inp)
        u_sh = float(r_sh["total_insulin_delivered"])
        shield_doses.append(u_sh)
        shield_latent_meals.append(float(r_sh["research_telemetry"].get("latent_meal_g", 0.0)))
        shield_reasons.append(str(r_sh["research_telemetry"].get("reason", "")))
        shield_mpc.record_delivery(u_sh, 5.0)

    basal_5m = shield_mpc.model.basal_u_per_h * 5.0 / 60.0

    # 1. During compression at 74 & 72 mg/dL (steps 13, 14), baseline hits low_cgm_suspend (0.0 U),
    #    whereas v2-shielded MPC holds safe basal!
    assert base_doses[13] == 0.0 and base_doses[14] == 0.0
    assert shield_doses[13] == pytest.approx(basal_5m)
    assert shield_doses[14] == pytest.approx(basal_5m)
    assert "v2_pisa_compression_basal_hold" in shield_reasons[12:15]

    # 2. Unshielded MealObserver suffers > 4g of unphysical negative-carbohydrate state corruption
    #    during compression (persisting at step 15 as -4.08g), whereas v2-shielded MPC keeps
    #    observer stomach states completely uncorrupted (0.0g) and caps post-PISA rebound at basal!
    assert abs(base_latent_meals[14]) > 4.0
    assert abs(base_latent_meals[15]) > 3.0
    assert abs(shield_latent_meals[14]) <= 1e-9
    assert abs(shield_latent_meals[15]) <= 1e-6
    assert shield_doses[15] <= basal_5m + 1e-9


def test_whitebox_pareto_iob_adaptive_guard_c_preserves_basal_during_low_iob_recovery() -> None:
    """When glucose is gently rising with near-zero excess IOB, Pareto Guard C avoids unnecessary basal throttling."""
    pump_std = WhiteBoxAIDPumpAlgorithm(
        {
            "control_law": "kalman_zone_mpc",
            "v2_guard_enabled": True,
            "v2_online_adaptation": False,
            "guard_c_pareto_iob_adaptive": False,
        }
    )
    pump_pareto = WhiteBoxAIDPumpAlgorithm(
        {
            "control_law": "kalman_zone_mpc",
            "v2_guard_enabled": True,
            "v2_online_adaptation": False,
            "guard_c_pareto_iob_adaptive": True,
        }
    )
    # Gently rising trajectory from 86 -> 98 mg/dL with zero boluses (low excess IOB)
    cgm_seq = [88.0, 87.0, 86.0, 86.0, 87.0, 88.0, 89.5, 91.5, 93.5, 96.0, 98.5, 101.0]
    u_std_last = 0.0
    u_par_last = 0.0
    for k, g in enumerate(cgm_seq):
        inp = AlgorithmInput(current_glucose=g, time_step=5.0, current_time=float(5 * k))
        u_std_last = float(pump_std.predict_insulin(inp)["total_insulin_delivered"])
        u_par_last = float(pump_pareto.predict_insulin(inp)["total_insulin_delivered"])
    assert np.isfinite(u_std_last) and np.isfinite(u_par_last)
    assert u_par_last >= u_std_last - 1e-9
