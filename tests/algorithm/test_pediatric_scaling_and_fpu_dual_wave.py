"""Unit tests for Priority 1 (Pediatric Basal/ISF Scaling) & Priority 3 (Warsaw-Hovorka FPU Dual-Wave)."""

from __future__ import annotations

import numpy as np
import pytest

from iints.api.base_algorithm import AlgorithmInput
from iints.core.algorithms.research_meal_mpc import ResearchMealMPC, ResearchMPCConfig
from iints.core.algorithms.whitebox_aid_pump import WhiteBoxAIDPumpAlgorithm
from iints.core.control.linear_plant import linearise
from iints.core.control.meal_observer import MealLinearModel, MealObserver
from iints.core.patient.hovorka_model import HovorkaPatientModel


def test_pediatric_basal_scaling_preserves_adults_and_protects_children() -> None:
    # Adult (basal=0.95, ISF=42): rho_ped == 1.0 -> bit-exact parity with unscaled mode
    adult_off = WhiteBoxAIDPumpAlgorithm(
        {"basal_rate_u_per_hr": 0.95, "isf": 42.0, "icr": 10.0, "pediatric_basal_scaling": False}
    )
    adult_on = WhiteBoxAIDPumpAlgorithm(
        {"basal_rate_u_per_hr": 0.95, "isf": 42.0, "icr": 10.0, "pediatric_basal_scaling": True}
    )
    assert adult_on._pediatric_scale_factor() == 1.0
    r_a0 = adult_off.predict_insulin(AlgorithmInput(current_glucose=185.0, time_step=5.0, current_time=0.0))
    r_a1 = adult_on.predict_insulin(AlgorithmInput(current_glucose=185.0, time_step=5.0, current_time=0.0))
    assert abs(r_a0["total_insulin_delivered"] - r_a1["total_insulin_delivered"]) < 1e-12

    # Toddler/Child (basal=0.22 U/hr, ISF=150 mg/dL/U): rho_ped ~ 0.259 -> dramatically safer dosing & IOB ceiling
    child_off = WhiteBoxAIDPumpAlgorithm(
        {"basal_rate_u_per_hr": 0.22, "isf": 150.0, "icr": 24.0, "pediatric_basal_scaling": False}
    )
    child_on = WhiteBoxAIDPumpAlgorithm(
        {"basal_rate_u_per_hr": 0.22, "isf": 150.0, "icr": 24.0, "pediatric_basal_scaling": True}
    )
    assert 0.20 <= child_on._pediatric_scale_factor() <= 0.30
    assert child_on._effective_iob_ceiling() < 1.65
    r_c0 = child_off.predict_insulin(AlgorithmInput(current_glucose=210.0, time_step=5.0, current_time=0.0))
    r_c1 = child_on.predict_insulin(AlgorithmInput(current_glucose=210.0, time_step=5.0, current_time=0.0))
    assert r_c1["total_insulin_delivered"] < r_c0["total_insulin_delivered"]


def test_warsaw_fpu_dual_wave_splits_upfront_bolus_and_suspends_on_low_cgm() -> None:
    carb_only = WhiteBoxAIDPumpAlgorithm({"basal_rate_u_per_hr": 0.85, "isf": 48.0, "icr": 10.0, "enable_fpu_dual_wave": False})
    dual_wave = WhiteBoxAIDPumpAlgorithm({"basal_rate_u_per_hr": 0.85, "isf": 48.0, "icr": 10.0, "enable_fpu_dual_wave": True})

    inp = AlgorithmInput(
        current_glucose=125.0,
        time_step=5.0,
        current_time=0.0,
        carb_intake=60.0,
        protein_intake=35.0,
        fat_intake=50.0,
    )
    r_std = carb_only.predict_insulin(inp)
    r_fpu = dual_wave.predict_insulin(inp)
    # High fat/protein splits upfront bolus (~53% immediate) and stores extended pool
    assert r_fpu["meal_bolus"] < 0.72 * r_std["meal_bolus"]
    assert dual_wave._fpu_delayed_bolus_pool_u > 2.5

    # On subsequent euglycemic steady step, extended micro-bolus releases safely
    r_step2 = dual_wave.predict_insulin(AlgorithmInput(current_glucose=132.0, time_step=5.0, current_time=5.0))
    assert r_step2["meal_bolus"] > 0.02

    # If glucose drops near hypoglycemia, extended FPU delivery is immediately withheld
    r_low = dual_wave.predict_insulin(AlgorithmInput(current_glucose=68.0, time_step=5.0, current_time=10.0))
    assert r_low["total_insulin_delivered"] == 0.0


def test_meal_observer_and_research_mpc_macronutrient_dual_wave() -> None:
    model = MealLinearModel.from_plant(linearise(HovorkaPatientModel(initial_glucose=115.0)))
    obs_fast = MealObserver(model)
    obs_fpu = MealObserver(model)

    obs_fast.announce_meal(60.0)
    obs_fpu.announce_meal(60.0, protein_grams=30.0, fat_grams=45.0)
    assert obs_fpu.x[8] < obs_fast.x[8]
    assert obs_fpu.delayed_fpu_grams > 20.0

    prev_pool = obs_fpu.delayed_fpu_grams
    obs_fpu.predict(delivered_units=0.07, minutes=5.0)
    assert obs_fpu.delayed_fpu_grams < prev_pool

    mpc = ResearchMealMPC(model, ResearchMPCConfig(horizon_steps=12))
    out_ok = mpc.predict_insulin(
        AlgorithmInput(current_glucose=120.0, time_step=5.0, current_time=0.0, carb_intake=50.0, protein_intake=25.0, fat_intake=35.0)
    )
    assert out_ok["total_insulin_delivered"] >= 0.0
    mpc.record_delivery(out_ok["total_insulin_delivered"], 5.0)

    # Negative fat/protein must trigger safe invalid_meal_input_suspend
    out_bad = mpc.predict_insulin(
        AlgorithmInput(current_glucose=120.0, time_step=5.0, current_time=5.0, carb_intake=10.0, fat_intake=-5.0)
    )
    assert out_bad["total_insulin_delivered"] == 0.0
    assert out_bad["research_telemetry"]["reason"] == "invalid_meal_input_suspend"


def test_whitebox_research_presets_and_nextgen_v3_wiring() -> None:
    from iints import WhiteBoxAIDPumpAlgorithm as TopLevelWhiteBox
    from iints.forecasting.sdk_bridge import resolve_v2_predictor_spec

    assert TopLevelWhiteBox is WhiteBoxAIDPumpAlgorithm
    presets = WhiteBoxAIDPumpAlgorithm.list_presets()
    assert presets == (
        "legacy_v1",
        "guarded_v2",
        "nextgen_v3",
        "nextgen_v3_pediatric",
        "nextgen_v3_online",
    )

    # Default constructor remains 100% backward-compatible
    default_alg = WhiteBoxAIDPumpAlgorithm()
    assert default_alg.active_preset is None
    assert default_alg.settings["v2_guard_enabled"] is False
    assert default_alg.settings["pediatric_basal_scaling"] is False
    assert default_alg.settings["evolved_regime_fusion"] is False

    # Flagship `nextgen_v3` preset enables all v3 components + evolved_v3 PISA onset gate
    v3_alg = WhiteBoxAIDPumpAlgorithm.from_preset("nextgen_v3")
    assert v3_alg.active_preset == "nextgen_v3"
    assert v3_alg.settings["v2_guard_enabled"] is True
    assert v3_alg.settings["v2_gate_mode"] == "evolved_v3"
    assert v3_alg.settings["guard_c_pareto_iob_adaptive"] is True
    assert v3_alg.settings["evolved_regime_fusion"] is True
    assert v3_alg.settings["pediatric_basal_scaling"] is True
    assert v3_alg.settings["enable_fpu_dual_wave"] is True
    assert v3_alg.settings["clinical_use"] is False
    assert v3_alg.settings["medical_device"] is False
    assert v3_alg._v2_bridge is not None
    assert v3_alg._v2_bridge.gated_v2.gate_mode == "evolved_v3"

    step_out = v3_alg.predict_insulin(
        AlgorithmInput(current_glucose=145.0, time_step=5.0, current_time=0.0, carb_intake=40.0, protein_intake=25.0, fat_intake=35.0)
    )
    tel = step_out["mathematical_telemetry"]
    assert tel["active_preset"] == "nextgen_v3"
    assert tel["clinical_use"] is False
    assert tel["medical_device"] is False
    assert tel["iints_v2_guard"]["enabled"] is True
    assert tel["iints_v2_guard"]["gate_mode"] == "evolved_v3"
    assert tel["fpu_delayed_pool_units"] > 0.5

    # Pediatric preset + caller overrides + dict-based alias `{"preset": "v3", ...}`
    ped_alg = WhiteBoxAIDPumpAlgorithm.from_preset(
        "nextgen_v3_pediatric",
        overrides={"basal_rate_u_per_hr": 0.25},
        isf=135.0,
    )
    assert ped_alg.active_preset == "nextgen_v3_pediatric"
    assert ped_alg.observer.basal_rate_u_hr == pytest.approx(0.25)
    assert ped_alg.observer.isf == pytest.approx(135.0)
    assert ped_alg._pediatric_scale_factor() < 0.35
    assert ped_alg._v2_bridge is not None
    assert ped_alg._v2_bridge.min_rho == pytest.approx(0.15)

    dict_alg = WhiteBoxAIDPumpAlgorithm(
        {"preset": "v3", "basal_rate_u_per_hr": 0.32, "isf": 115.0, "clinical_use": True}
    )
    assert dict_alg.active_preset == "nextgen_v3"
    assert dict_alg.settings["clinical_use"] is False
    assert dict_alg.settings["medical_device"] is False
    assert dict_alg._v2_bridge is not None
    assert dict_alg._v2_bridge.min_rho == pytest.approx(0.15)

    # Simulator bridge alias for v3 evolved forecaster
    b_v3 = resolve_v2_predictor_spec("v3_evolved_int8")
    assert b_v3 is not None
    assert b_v3.gate_mode == "evolved_v3"

    with pytest.raises(ValueError, match="Unknown WhiteBoxAIDPumpAlgorithm preset"):
        WhiteBoxAIDPumpAlgorithm.from_preset("nonexistent_preset")
