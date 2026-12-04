"""M1/M2 and R6/R7: a real glucose balance, and literature PK defaults.

These are behaviour changes, so each one is pinned together with the escape
hatch that reproduces the previous behaviour on purpose.
"""
from __future__ import annotations

import pytest

from iints.core.patient import calibration as cal
from iints.core.patient.bergman_model import (
    DEFAULT_EGP_INSULIN_SUPPRESSION,
    DEFAULT_GASTRIC_EMPTYING_MINUTES,
    DEFAULT_INSULIN_ABSORPTION_TMAX_MINUTES,
    BergmanPatientModel,
)
from iints.core.patient.models import CustomPatientModel

ISF, TARGET, BASAL = 50.0, 120.0, 0.8


def _custom(**changes):
    def factory():
        return CustomPatientModel(
            insulin_sensitivity=ISF, initial_glucose=TARGET,
            basal_insulin_rate=BASAL, basal_glucose_target=TARGET, **changes)
    return factory


def _bergman(**changes):
    def factory():
        return BergmanPatientModel(
            insulin_sensitivity=ISF, initial_glucose=TARGET,
            basal_insulin_rate=BASAL, **changes)
    return factory


# --- M1/M2: the Custom model now has a glucose balance --------------------

def test_m1_a_programmed_basal_no_longer_drives_the_patient_down():
    """Before the repair a 0.8 U/h basal settled the patient near 88 mg/dL."""
    drift = cal.measure_fasting_drift(_custom(), BASAL, hours=24.0)
    assert abs(drift["max_abs_drift_mgdl"]) < 1.0, drift
    assert drift["min_glucose_mgdl"] == pytest.approx(TARGET, abs=1.0)


def test_m1_the_old_behaviour_is_still_reachable_on_purpose():
    drift = cal.measure_fasting_drift(
        _custom(endogenous_production_scale=0.0), BASAL, hours=24.0)
    assert drift["max_abs_drift_mgdl"] > 50.0, drift


@pytest.mark.parametrize("rate", [0.4, 0.8, 1.2])
def test_m2_the_balance_holds_at_every_basal_rate(rate):
    def factory():
        return CustomPatientModel(
            insulin_sensitivity=ISF, initial_glucose=150.0,
            basal_insulin_rate=rate, basal_glucose_target=150.0)
    drift = cal.measure_fasting_drift(factory, rate, hours=24.0)
    assert abs(drift["max_abs_drift_mgdl"]) < 2.0, (rate, drift)


def test_the_patient_starts_with_basal_insulin_already_on_board():
    """A steady-state patient has been on its basal rate all along."""
    primed = CustomPatientModel(basal_insulin_rate=BASAL)
    bare = CustomPatientModel(basal_insulin_rate=BASAL,
                              endogenous_production_scale=0.0)
    assert primed.active_insulin_doses, "priming produced no doses"
    assert not bare.active_insulin_doses
    delivered = sum(dose["amount"] for dose in primed.active_insulin_doses)
    duration, _peak = primed._effective_insulin_curve()
    assert delivered == pytest.approx(BASAL * duration / 60.0, rel=0.05)


def test_stopping_the_pump_now_raises_glucose():
    """With production in place, removing insulin has a direction."""
    stop = cal.measure_pump_stop_response(_custom(), BASAL)
    assert 0.20 <= stop["slope_1_to_4h_mgdl_per_min"] <= 1.20, stop


def test_a_bolus_still_lowers_glucose_by_about_one_isf():
    realised = cal.measure_insulin_sensitivity_factor(_custom(), BASAL)
    assert 0.75 <= realised / ISF <= 1.25, realised


# --- R6/R7: shipped insulin absorption and gastric emptying ---------------

def test_r6_the_shipped_plasma_peak_is_inside_the_reported_range():
    tmax = cal.measure_plasma_insulin_tmax(_bergman(), BASAL)
    assert 40.0 <= tmax <= 90.0, tmax
    assert tmax < 75.0, ("the pre-repair default produced about 80 min", tmax)


def test_r6_an_explicit_insulin_peak_time_still_drives_absorption():
    """The related field must not become inert, as it did in R9."""
    legacy = cal.measure_plasma_insulin_tmax(
        _bergman(insulin_peak_time=100.0), BASAL)
    shipped = cal.measure_plasma_insulin_tmax(_bergman(), BASAL)
    assert legacy > shipped + 15.0, (legacy, shipped)


@pytest.mark.parametrize("requested,expected", [(40.0, 45.0), (90.0, 95.0)])
def test_r6_an_explicit_override_wins_over_everything(requested, expected):
    tmax = cal.measure_plasma_insulin_tmax(
        _bergman(insulin_absorption_tmax_minutes=requested,
                 insulin_peak_time=100.0), BASAL)
    assert tmax == pytest.approx(expected, abs=5.0)


def test_r7_shipped_gastric_emptying_follows_the_literature():
    patient = BergmanPatientModel(insulin_sensitivity=ISF, initial_glucose=TARGET)
    assert patient.params.tau_meal == pytest.approx(DEFAULT_GASTRIC_EMPTYING_MINUTES)


def test_r7_an_explicit_carb_duration_keeps_the_old_derivation():
    patient = BergmanPatientModel(insulin_sensitivity=ISF, initial_glucose=TARGET,
                                  carb_absorption_duration_minutes=300.0)
    assert patient.params.tau_meal == pytest.approx(100.0)


def test_the_shipped_constants_are_the_ones_the_register_documents():
    assert DEFAULT_INSULIN_ABSORPTION_TMAX_MINUTES == 55.0
    assert DEFAULT_GASTRIC_EMPTYING_MINUTES == 40.0


# --- R4: production that insulin can suppress ----------------------------

def test_r4_stopping_the_pump_now_produces_a_clinical_rise():
    """Before the repair the pump-stop slope was 0.06 mg/dL/min."""
    stop = cal.measure_pump_stop_response(_bergman(), BASAL)
    assert 0.20 <= stop["slope_1_to_4h_mgdl_per_min"] <= 1.20, stop


def test_r4_the_published_model_is_still_reachable():
    """Suppression 0.0 is the textbook minimal model: it returns to Gb."""
    stop = cal.measure_pump_stop_response(
        _bergman(egp_insulin_suppression=0.0), BASAL)
    assert stop["slope_1_to_4h_mgdl_per_min"] < 0.20, stop


def test_r4_the_basal_steady_state_is_untouched():
    """At basal insulin the production factor is exactly one."""
    for suppression in (0.0, DEFAULT_EGP_INSULIN_SUPPRESSION, 1.0):
        drift = cal.measure_fasting_drift(
            _bergman(egp_insulin_suppression=suppression), BASAL, hours=24.0)
        assert drift["max_abs_drift_mgdl"] < 5.0, (suppression, drift)


def test_r4_more_suppression_means_a_steeper_rise():
    slopes = [cal.measure_pump_stop_response(
        _bergman(egp_insulin_suppression=s), BASAL)["slope_1_to_4h_mgdl_per_min"]
        for s in (0.0, 0.392, 1.0)]
    assert slopes == sorted(slopes), slopes


def test_r4_the_shipped_value_is_the_derived_one_not_the_convenient_one():
    """0.392 comes from the Hovorka EGP suppression; 1.0 would pass more bands."""
    assert DEFAULT_EGP_INSULIN_SUPPRESSION == pytest.approx(0.392)


def test_r4_a_negative_suppression_is_rejected():
    with pytest.raises(ValueError):
        BergmanPatientModel(insulin_sensitivity=ISF, egp_insulin_suppression=-0.1)
