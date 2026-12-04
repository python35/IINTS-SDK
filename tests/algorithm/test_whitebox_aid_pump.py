from __future__ import annotations

import numpy as np
import pytest

from iints.api.base_algorithm import AlgorithmInput
from iints.core.algorithms.whitebox_aid_pump import (
    AID_PUMP_FORMULAS,
    BionicPancreasAutonomousPumpAlgorithm,
    CambridgeBayesianMPCPumpAlgorithm,
    KalmanZoneMPCPumpAlgorithm,
    MedtronicPIDIFBPumpAlgorithm,
    OpenAPSOREF1SMBPumpAlgorithm,
    TrajectoryImpulsePumpAlgorithm,
    WhiteBoxAIDPumpAlgorithm,
    WhiteBoxPumpStateEstimator,
    bayesian_isf_multiplier_update,
    biexponential_iob_fraction,
    body_weight_autonomous_profile,
    kovatchev_symmetrized_risk,
    logarithmic_dynamic_isf,
)
from iints.core.patient import PatientModel
from iints.core.simulator import Simulator, StressEvent


def _input(**overrides: object) -> AlgorithmInput:
    payload = {
        "current_glucose": 110.0,
        "time_step": 5.0,
        "insulin_on_board": 0.0,
        "carb_intake": 0.0,
        "patient_state": {},
        "current_time": 0.0,
        "glucose_trend_mgdl_min": 0.0,
        "predicted_glucose_30min": 110.0,
        "isf": 50.0,
        "icr": 10.0,
    }
    payload.update(overrides)
    return AlgorithmInput(**payload)


def test_aid_pump_formulas_registered() -> None:
    expected_ids = {
        "P01_BIEXPONENTIAL_INSULIN_PK_KERNEL",
        "P02_GLUCOSE_RESIDUAL_KALMAN_OBSERVER",
        "P03_STEIL_PID_IFB_LAW",
        "P04_TRAJECTORY_IMPULSE_LAW",
        "P05_KALMAN_ZONE_MPC_LAW",
        "P06_OREF1_LOGARITHMIC_DYNISF_SMB_LAW",
        "P07_CAMBRIDGE_BAYESIAN_ADAPTIVE_ISF_LAW",
        "P08_BIONIC_PANCREAS_BODY_WEIGHT_AUTONOMOUS_LAW",
    }
    formula_ids = {spec.formula_id for spec in AID_PUMP_FORMULAS}
    assert formula_ids == expected_ids
    for spec in AID_PUMP_FORMULAS:
        assert spec.latex_expression
        assert spec.canonical_expression
        assert spec.literature_basis


def test_biexponential_iob_boundary_and_conservation() -> None:
    iob_zero, act_zero = biexponential_iob_fraction(0.0, peak_minutes=55.0, dia_minutes=300.0)
    assert iob_zero == pytest.approx(1.0)
    assert act_zero == pytest.approx(0.0)

    iob_end, act_end = biexponential_iob_fraction(300.0, peak_minutes=55.0, dia_minutes=300.0)
    assert iob_end == pytest.approx(0.0, abs=1e-9)
    assert act_end == pytest.approx(0.0, abs=1e-9)

    grid = np.linspace(0.0, 300.0, 601)
    pairs = [
        biexponential_iob_fraction(float(t), peak_minutes=55.0, dia_minutes=300.0)
        for t in grid
    ]
    iobs = np.array([p[0] for p in pairs])
    acts = np.array([p[1] for p in pairs])

    assert np.all(np.diff(iobs) <= 1e-12)
    integral_activity = float(np.trapezoid(acts, grid))
    assert integral_activity == pytest.approx(1.0, rel=1e-3)


def test_kovatchev_risk_and_logarithmic_dynisf_and_bayesian_update() -> None:
    # At euglycemic center (~112.5 mg/dL), Kovatchev f(G) is near 0 and brake_factor is near 1.0
    f_mid, rl_mid, rh_mid, brake_mid = kovatchev_symmetrized_risk(112.5)
    assert abs(f_mid) < 0.05
    assert rl_mid < 0.05
    assert rh_mid < 0.05
    assert brake_mid == pytest.approx(1.0, rel=1e-2)

    # At hypoglycemia (55 mg/dL), rl_low_risk is large and brake_factor strongly attenuates basal
    _, rl_low, rh_low, brake_low = kovatchev_symmetrized_risk(55.0)
    assert rl_low > 15.0
    assert rh_low == 0.0
    assert brake_low < 0.45

    # Logarithmic Dynamic ISF decreases monotonically as glucose rises (reflecting hyperglycemia resistance)
    isf_90 = logarithmic_dynamic_isf(90.0, tdd_units=40.0, nominal_isf=50.0)
    isf_180 = logarithmic_dynamic_isf(180.0, tdd_units=40.0, nominal_isf=50.0)
    isf_280 = logarithmic_dynamic_isf(280.0, tdd_units=40.0, nominal_isf=50.0)
    assert isf_90 > isf_180 > isf_280

    # Bayesian ISF multiplier decreases when residual is positive (resistance) and increases when negative
    theta_resistant = bayesian_isf_multiplier_update(
        1.0, glucose_residual_mgdl_min=1.2, expected_insulin_drop_mgdl_min=-0.5
    )
    theta_sensitive = bayesian_isf_multiplier_update(
        1.0, glucose_residual_mgdl_min=-1.2, expected_insulin_drop_mgdl_min=-0.5
    )
    assert theta_resistant < 1.0 < theta_sensitive

    # Body-weight autonomous profile scales linearly with weight
    prof_70 = body_weight_autonomous_profile(70.0)
    assert prof_70["estimated_tdd_units"] == pytest.approx(38.5)
    assert prof_70["isf_mgdl_per_u"] == pytest.approx(1800.0 / 38.5)


def test_state_estimator_exact_pk_steady_state_and_no_state_peeking() -> None:
    estimator_a = WhiteBoxPumpStateEstimator(
        basal_rate_u_hr=0.9,
        tau_sc_minutes=50.0,
        tau_p_minutes=65.0,
    )
    estimator_b = WhiteBoxPumpStateEstimator(
        basal_rate_u_hr=0.9,
        tau_sc_minutes=50.0,
        tau_p_minutes=65.0,
    )

    step_u = (1.5 / 60.0) * 5.0  # Constant 1.5 U/hr infusion

    snap_a = None
    snap_b = None
    for step_idx in range(180):
        inp_a = _input(
            current_glucose=115.0,
            current_time=step_idx * 5.0,
            patient_state={},
        )
        inp_b = _input(
            current_glucose=115.0,
            current_time=step_idx * 5.0,
            patient_state={"S1": 999.0, "S2": 888.0, "Q1": 777.0, "I": 666.0},
        )
        snap_a = estimator_a.observe(inp_a)
        snap_b = estimator_b.observe(inp_b)
        estimator_a.record_delivery(step_u, dt=5.0)
        estimator_b.record_delivery(step_u, dt=5.0)

    assert snap_a is not None and snap_b is not None
    assert snap_a.subcut_insulin_norm_u_hr == pytest.approx(1.5, rel=1e-2)
    assert snap_a.plasma_insulin_norm_u_hr == pytest.approx(1.5, rel=1e-2)
    assert snap_a.filtered_glucose_mgdl == pytest.approx(snap_b.filtered_glucose_mgdl, abs=1e-12)
    assert snap_a.subcut_insulin_norm_u_hr == pytest.approx(
        snap_b.subcut_insulin_norm_u_hr, abs=1e-12
    )
    assert snap_a.plasma_insulin_norm_u_hr == pytest.approx(
        snap_b.plasma_insulin_norm_u_hr, abs=1e-12
    )


@pytest.mark.parametrize(
    "algo_cls",
    [
        WhiteBoxAIDPumpAlgorithm,
        MedtronicPIDIFBPumpAlgorithm,
        TrajectoryImpulsePumpAlgorithm,
        KalmanZoneMPCPumpAlgorithm,
        OpenAPSOREF1SMBPumpAlgorithm,
        CambridgeBayesianMPCPumpAlgorithm,
        BionicPancreasAutonomousPumpAlgorithm,
    ],
)
def test_all_whitebox_pump_laws_plgs_and_hyperglycemia_response(
    algo_cls: type[WhiteBoxAIDPumpAlgorithm],
) -> None:
    algo = algo_cls()

    # 1. Predictive Low-Glucose Suspend (PLGS)
    low_res = algo.predict_insulin(
        _input(
            current_glucose=72.0,
            predicted_glucose_30min=65.0,
            glucose_trend_mgdl_min=-1.5,
        )
    )
    assert low_res["total_insulin_delivered"] == pytest.approx(0.0)
    assert low_res["observable_only"] is True
    assert low_res["peeks_patient_state"] is False

    # 2. Hyperglycemia + Meal response
    algo.reset()
    high_res = algo.predict_insulin(
        _input(
            current_glucose=225.0,
            predicted_glucose_30min=245.0,
            glucose_trend_mgdl_min=1.8,
            carb_intake=45.0,
            insulin_on_board=0.2,
        )
    )
    assert high_res["total_insulin_delivered"] > 0.5
    assert high_res["meal_bolus"] > 0.0
    assert high_res["peeks_patient_state"] is False
    telemetry = high_res["mathematical_telemetry"]
    assert "observer" in telemetry
    assert "pid_ifb" in telemetry
    assert "trajectory_impulse" in telemetry
    assert "kalman_zone_mpc" in telemetry
    assert "oref1_smb" in telemetry
    assert "camaps_bayesian_mpc" in telemetry
    assert "bionic_autonomous" in telemetry


def test_high_iob_guard_suppresses_auto_correction() -> None:
    algo = WhiteBoxAIDPumpAlgorithm(
        settings={"iob_ceiling_units": 3.0, "basal_rate_u_per_hr": 0.9}
    )
    res = algo.predict_insulin(
        _input(
            current_glucose=210.0,
            predicted_glucose_30min=220.0,
            glucose_trend_mgdl_min=0.8,
            insulin_on_board=4.5,
            carb_intake=0.0,
        )
    )
    assert res["correction_bolus"] == pytest.approx(0.0)


def test_whitebox_pump_closed_loop_simulation_with_patient_model() -> None:
    patient = PatientModel(initial_glucose=145.0)
    algorithm = WhiteBoxAIDPumpAlgorithm()
    sim = Simulator(
        patient_model=patient,
        algorithm=algorithm,
        time_step=5,
        seed=42,
    )
    sim.add_stress_event(StressEvent(start_time=15, event_type="meal", value=35.0))
    df, safety_report = sim.run(duration_minutes=90)
    assert len(df) == 18
    assert (df["glucose_actual_mgdl"] > 40.0).all()
    assert (df["delivered_insulin_units"] >= 0.0).all()
    assert df["delivered_insulin_units"].sum() > 0.5
    assert safety_report is not None


def test_whitebox_pump_metadata_is_distinct() -> None:
    algos = [
        WhiteBoxAIDPumpAlgorithm(),
        MedtronicPIDIFBPumpAlgorithm(),
        TrajectoryImpulsePumpAlgorithm(),
        KalmanZoneMPCPumpAlgorithm(),
        OpenAPSOREF1SMBPumpAlgorithm(),
        CambridgeBayesianMPCPumpAlgorithm(),
        BionicPancreasAutonomousPumpAlgorithm(),
    ]
    names = [a.get_algorithm_metadata().name for a in algos]
    assert len(set(names)) == 7
