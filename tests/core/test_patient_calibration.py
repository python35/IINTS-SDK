"""Tests for physiological calibration of the virtual patients.

The point of these tests is identifiability: a configured clinical knob must
have a measurable physiological consequence. They therefore assert on
*measured* behaviour (paired simulations) rather than on stored attributes.
"""
from __future__ import annotations

import pytest

from iints.core.patient.bergman_model import BergmanPatientModel
from iints.core.patient.calibration import (
    calibrate_carb_factor,
    calibrate_hovorka,
    hovorka_euglycaemic_basal_rate,
    measure_fasting_drift,
    measure_insulin_sensitivity_factor,
    measure_plasma_insulin_tmax,
    run_protocol,
)
from iints.core.patient.hovorka_model import HovorkaPatientModel


@pytest.fixture(scope="module")
def calibration_isf50():
    return calibrate_hovorka(insulin_sensitivity=50.0, target_glucose_mgdl=120.0)


@pytest.fixture(scope="module")
def calibration_isf30():
    return calibrate_hovorka(insulin_sensitivity=30.0, target_glucose_mgdl=120.0)


def test_legacy_constructor_keeps_fitting_sensitivity_to_the_basal_rate() -> None:
    patient = HovorkaPatientModel(basal_insulin_rate=0.8, insulin_sensitivity=50.0,
                                  initial_glucose=120.0)
    assert patient._basal_parameter_scale == pytest.approx(0.4707, abs=5e-4)


def test_calibrated_patient_realises_its_configured_isf(calibration_isf50) -> None:
    assert calibration_isf50.converged
    assert calibration_isf50.realised_isf_mgdl_per_u == pytest.approx(50.0, abs=1.0)
    assert calibration_isf50.basal_insulin_rate > 0.0


def test_calibrated_patient_holds_its_fasting_target(calibration_isf50) -> None:
    assert calibration_isf50.fasting_drift_mgdl < 1.0


def test_insulin_sensitivity_factor_is_identifiable_after_calibration(
        calibration_isf50, calibration_isf30) -> None:
    """Two patients that differ only in ISF must differ in insulin response."""
    assert calibration_isf30.realised_isf_mgdl_per_u == pytest.approx(30.0, abs=1.0)
    assert (calibration_isf50.realised_isf_mgdl_per_u
            > calibration_isf30.realised_isf_mgdl_per_u + 10.0)
    # A less sensitive patient needs more basal insulin to hold the same
    # fasting target. (The scale itself may land on the same value: the
    # configured ISF already enters the effective sensitivity as ISF/50.)
    assert (calibration_isf30.basal_insulin_rate
            > calibration_isf50.basal_insulin_rate + 0.1)


def test_derived_basal_rate_is_a_true_equilibrium(calibration_isf50) -> None:
    drift = measure_fasting_drift(calibration_isf50.build,
                                  calibration_isf50.basal_insulin_rate, hours=24.0)
    assert drift["max_abs_drift_mgdl"] < 1.0
    assert drift["final_glucose_mgdl"] == pytest.approx(120.0, abs=1.0)


def test_euglycaemic_basal_rate_matches_the_simulated_equilibrium() -> None:
    patient = HovorkaPatientModel(initial_glucose=130.0, insulin_sensitivity_scale=0.6)
    effective = 0.6 * patient._clinical_sensitivity_scale
    basal = hovorka_euglycaemic_basal_rate(
        patient.params, 130.0, transport_scale=effective,
        disposal_scale=effective, egp_scale=effective)

    def factory():
        return HovorkaPatientModel(initial_glucose=130.0, basal_insulin_rate=basal,
                                   insulin_sensitivity_scale=0.6)

    assert measure_fasting_drift(factory, basal, hours=12.0)["max_abs_drift_mgdl"] < 1.0


def test_measure_clinical_parameters_reports_configured_and_realised(
        calibration_isf50) -> None:
    report = calibration_isf50.build().measure_clinical_parameters()
    assert report["configured_isf_mgdl_per_u"] == pytest.approx(50.0)
    assert report["realised_isf_mgdl_per_u"] == pytest.approx(50.0, abs=1.5)
    assert report["euglycaemic_basal_u_per_h"] == pytest.approx(
        report["configured_basal_u_per_h"], abs=1e-3)
    assert report["fasting_max_abs_drift_mgdl"] < 1.0


def test_state_round_trip_preserves_the_calibration(calibration_isf50) -> None:
    patient = calibration_isf50.build()
    clone = HovorkaPatientModel(initial_glucose=95.0, basal_insulin_rate=0.3)
    clone.set_state(patient.get_state())
    assert clone._basal_parameter_scale == pytest.approx(
        patient._basal_parameter_scale)


def test_minimum_glucose_domain_is_enforced_when_requested() -> None:
    patient = HovorkaPatientModel(initial_glucose=120.0, insulin_sensitivity_scale=1.0,
                                  min_glucose_mgdl=20.0, max_glucose_rate_mgdl_per_min=0.0)
    run = run_protocol(patient, 24 * 60.0, 3.0, dt=5.0)
    assert run["aborted"]
    assert "20.0 mg/dL domain" in run["error"]


def test_calibrated_carb_factor_returns_the_patient_to_baseline(calibration_isf50) -> None:
    ratio = calibrate_carb_factor(calibration_isf50, meal_grams=60.0)
    assert 3.0 < ratio < 40.0
    model = calibration_isf50.build(carb_factor=ratio)
    run = run_protocol(model, 6 * 60.0, calibration_isf50.basal_insulin_rate, dt=5.0,
                       meals={0.0: 60.0}, boluses={0.0: 60.0 / ratio})
    assert abs(run["glucose"][-1] - run["glucose"][0]) < 5.0


def test_bergman_basal_rate_is_inert_in_legacy_mode() -> None:
    ends = []
    for basal in (0.4, 1.6):
        model = BergmanPatientModel(basal_insulin_rate=basal, initial_glucose=120.0)
        ends.append(run_protocol(model, 12 * 60.0, basal, dt=5.0)["glucose"][-1])
    assert abs(ends[0] - ends[1]) < 1.0


def test_bergman_physiological_reference_restores_a_basal_dose_response() -> None:
    ends = []
    for basal in (0.4, 1.6):
        model = BergmanPatientModel(basal_insulin_rate=basal, initial_glucose=120.0,
                                    insulin_action_reference="plasma_ib")
        ends.append(run_protocol(model, 12 * 60.0, basal, dt=5.0)["glucose"][-1])
    assert ends[1] < ends[0] - 5.0


def test_bergman_absorption_and_emptying_can_be_set_from_literature() -> None:
    model = BergmanPatientModel(initial_glucose=120.0,
                                insulin_absorption_tmax_minutes=55.0,
                                gastric_emptying_minutes=40.0)
    assert model.params.k_a == pytest.approx(1.0 / 55.0)
    assert model.params.tau_meal == pytest.approx(40.0)


def test_unknown_insulin_action_reference_is_rejected() -> None:
    with pytest.raises(ValueError, match="insulin_action_reference"):
        BergmanPatientModel(insulin_action_reference="magic")


# --------------------------------------------------------------------------
# R9: a documented parameter the ODE never read
# --------------------------------------------------------------------------
def _hovorka_factory(**params):
    import dataclasses

    base = HovorkaPatientModel(initial_glucose=120.0).params
    replaced = dataclasses.replace(base, **params)

    def factory():
        return HovorkaPatientModel(
            initial_glucose=120.0, basal_insulin_rate=0.64,
            insulin_sensitivity_scale=0.5858, hovorka_params=replaced,
            max_glucose_rate_mgdl_per_min=10.0, min_glucose_mgdl=20.0)

    return factory


def test_r9_t_max_i_reaches_the_ode():
    """A published parameter set sets t_max_I; the ODE must honour it.

    Before R9 the absorption time came from a hard-coded insulin-type table
    and `t_max_I` was stored but never read, so every parameter set silently
    ran at 55 minutes.
    """
    peaks = {t: measure_plasma_insulin_tmax(_hovorka_factory(t_max_I=t), 0.64)
             for t in (25.0, 55.0, 90.0)}
    assert peaks[25.0] < peaks[55.0] < peaks[90.0]
    assert peaks[90.0] - peaks[25.0] > 30.0


def test_r9_insulin_type_table_still_applies_at_the_default():
    """The table keeps working while t_max_I is left alone (no behaviour change)."""
    fast = measure_plasma_insulin_tmax(_hovorka_factory(insulin_type="fiasp"), 0.64)
    slow = measure_plasma_insulin_tmax(_hovorka_factory(insulin_type="regular"), 0.64)
    default = measure_plasma_insulin_tmax(
        _hovorka_factory(insulin_type="novolog"), 0.64)
    assert fast < default < slow


def test_r9_explicit_override_still_wins():
    peak = measure_plasma_insulin_tmax(
        _hovorka_factory(t_max_I=90.0, t_max_I_override=30.0), 0.64)
    reference = measure_plasma_insulin_tmax(_hovorka_factory(t_max_I=90.0), 0.64)
    assert peak < reference


def test_r10_absorption_rate_survives_a_parameter_object():
    """R10: supplying a parameter object must not drop the absorption rate.

    A parameter object whose fields equal the defaults must reproduce the
    default model exactly; before R10 it silently reverted t_max_G.
    """
    import dataclasses

    from iints.core.patient.hovorka_model import HovorkaParameters

    rate = 0.0125
    without = HovorkaPatientModel(initial_glucose=120.0, basal_insulin_rate=0.5,
                                  glucose_absorption_rate=rate,
                                  max_glucose_rate_mgdl_per_min=10.0)
    with_default_params = HovorkaPatientModel(
        initial_glucose=120.0, basal_insulin_rate=0.5,
        glucose_absorption_rate=rate, hovorka_params=HovorkaParameters(),
        max_glucose_rate_mgdl_per_min=10.0)
    assert without.params.t_max_G == pytest.approx(1.0 / rate)
    assert with_default_params.params.t_max_G == pytest.approx(without.params.t_max_G)

    explicit = HovorkaPatientModel(
        initial_glucose=120.0, basal_insulin_rate=0.5,
        glucose_absorption_rate=rate,
        hovorka_params=dataclasses.replace(HovorkaParameters(), t_max_G=30.0),
        max_glucose_rate_mgdl_per_min=10.0)
    assert explicit.params.t_max_G == pytest.approx(30.0)


def _quiet_run(patient, minutes: int = 120) -> float:
    """Run the patient at its own basal rate and report the final glucose."""
    rate = patient.basal_insulin_rate
    glucose = patient.current_glucose
    for _ in range(minutes // 5):
        glucose = patient.update(5.0, rate * 5.0 / 60.0, 0.0)
    return float(glucose)


def test_r11_anchor_glucose_preserves_the_compartment_ratio():
    """Writing Q1 alone leaves the slow compartment behind."""
    patient = HovorkaPatientModel(initial_glucose=120.0)
    before = patient.get_state()["ode_state"]
    ratio_before = before[1] / before[0]
    patient.anchor_glucose(80.0)
    after = patient.get_state()["ode_state"]
    assert after[0] == pytest.approx(80.0 * patient._glucose_volume_dl())
    assert after[1] / after[0] == pytest.approx(ratio_before, rel=1e-12)
    assert patient.current_glucose == pytest.approx(80.0)


def test_r11_anchor_without_rescaling_drifts_back():
    """The old behaviour pulls the glucose back toward the pre-anchor level."""
    def anchored(rescale: bool) -> float:
        patient = HovorkaPatientModel(initial_glucose=120.0)
        for _ in range(24):          # settle two hours at the basal rate
            patient.update(5.0, patient.basal_insulin_rate * 5.0 / 60.0, 0.0)
        patient.anchor_glucose(80.0, rescale_slow_compartment=rescale)
        return _quiet_run(patient)

    consistent = anchored(True)
    legacy = anchored(False)
    assert legacy > consistent + 5.0, (legacy, consistent)
    assert abs(consistent - 80.0) < abs(legacy - 80.0)


def test_r11_anchor_glucose_rejects_impossible_values():
    patient = HovorkaPatientModel(initial_glucose=120.0)
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            patient.anchor_glucose(bad)
