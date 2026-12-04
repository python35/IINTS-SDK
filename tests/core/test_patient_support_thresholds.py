"""The patient support register, enforced.

`iints.core.patient.support` declares, per backend, which behavioural bands it
is required to meet and which are out of scope. This module measures the real
behaviour and checks both directions:

* a required band must be met - a release fails if a supported backend drifts;
* an out-of-scope claim must still be true - a release fails if the register
  has gone stale because a model was improved without updating it.

The second direction is the one that keeps the document honest. Without it a
support table degrades into a list of excuses nobody rechecks.

Runtime is a few minutes: every number here comes from a simulation, not from
a stored constant.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from iints.core.patient.advanced_metabolic_model import AdvancedMetabolicModel
from iints.core.patient.bergman_model import BergmanPatientModel
from iints.core.patient.calibration import (measure_basal_dose_response,
                                            measure_fasting_drift,
                                            measure_insulin_sensitivity_factor,
                                            measure_plasma_insulin_tmax,
                                            measure_pump_stop_response,
                                            run_protocol)
from iints.core.patient.hovorka_model import HovorkaPatientModel
from iints.core.patient.models import CustomPatientModel
from iints.core.patient.support import (ACCEPTANCE_BANDS, PATIENT_SUPPORT,
                                        check_parameter_domain,
                                        supported_backends, within_band)

ISF = 50.0
TARGET = 120.0
BASAL = 0.8
CARB_FACTOR = 10.0


# --------------------------------------------------------------------------
# the register itself
# --------------------------------------------------------------------------
def test_every_band_has_bounds_a_unit_and_a_source():
    for key, band in ACCEPTANCE_BANDS.items():
        assert band.key == key
        assert band.low <= band.high
        assert band.unit
        assert len(band.source) > 20
        assert band.origin in {"literature", "literature_with_margin",
                               "design_requirement"}


def test_every_backend_accounts_for_every_band():
    for name, support in PATIENT_SUPPORT.items():
        covered = set(support.required_bands) | set(support.out_of_scope)
        missing = set(ACCEPTANCE_BANDS) - covered
        assert not missing, f"{name} says nothing about {sorted(missing)}"
        for band_key, reason in support.out_of_scope.items():
            assert len(reason) > 15, f"{name}.{band_key} needs a real reason"


def test_a_supported_backend_exists_and_carries_every_band():
    supported = supported_backends()
    assert supported, "no backend is supported for physiological claims"
    for name in supported:
        assert set(PATIENT_SUPPORT[name].required_bands) == set(ACCEPTANCE_BANDS)
        assert not PATIENT_SUPPORT[name].out_of_scope


def test_default_clinical_values_lie_inside_the_declared_domain():
    for name in PATIENT_SUPPORT:
        assert not check_parameter_domain(
            name, insulin_sensitivity=ISF, carb_factor=CARB_FACTOR,
            basal_insulin_rate=BASAL, initial_glucose=TARGET)


def test_domain_check_reports_a_value_outside_the_range():
    violations = check_parameter_domain("bergman", basal_insulin_rate=9.0)
    assert len(violations) == 1 and "basal_insulin_rate" in violations[0]


def test_unknown_names_are_rejected():
    with pytest.raises(KeyError):
        check_parameter_domain("not_a_backend", insulin_sensitivity=ISF)


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------
def _measure(factory, basal_u_per_h: float, carb_factor: float) -> dict:
    """Every band for one backend, as measured. NaN where the run aborts."""
    fasting = measure_fasting_drift(factory, basal_u_per_h, hours=24.0, dt=5.0)
    pump_stop = measure_pump_stop_response(factory, basal_u_per_h, hours=8.0, dt=5.0)
    basal_response = measure_basal_dose_response(factory, basal_u_per_h,
                                                 hours=12.0, dt=5.0)
    meal = run_protocol(factory(), 360.0, basal_u_per_h, dt=5.0,
                        meals={0.0: 60.0},
                        boluses={0.0: 60.0 / carb_factor})
    meal_glucose = meal["glucose"]
    try:
        realised_isf = measure_insulin_sensitivity_factor(
            factory, basal_u_per_h, hours=8.0, dt=5.0)
    except Exception:
        realised_isf = float("nan")
    return {
        "fasting_drift_24h_mgdl": fasting["max_abs_drift_mgdl"],
        "fasting_min_glucose_mgdl": float(np.min(
            run_protocol(factory(), 1440.0, basal_u_per_h, dt=5.0)["glucose"])),
        "pump_stop_slope_mgdl_per_min": pump_stop["slope_1_to_4h_mgdl_per_min"],
        "realised_isf_ratio": realised_isf / ISF,
        "plasma_insulin_tmax_minutes": measure_plasma_insulin_tmax(
            factory, basal_u_per_h),
        "basal_dose_response_range_mgdl": basal_response["range_mgdl"],
        "matched_meal_deviation_6h_mgdl": (
            float("nan") if meal["aborted"]
            else float(meal_glucose[-1] - meal_glucose[0])),
        "matched_meal_min_glucose_mgdl": (
            float("nan") if meal["aborted"] else float(np.min(meal_glucose))),
        "_aborted": {
            "fasting": bool(fasting.get("aborted", False)),
            "pump_stop": bool(pump_stop["aborted"]),
            "basal_response": bool(basal_response["aborted"]),
            "meal": bool(meal["aborted"]),
        },
    }


@pytest.fixture(scope="module")
def calibrated_hovorka():
    patient = HovorkaPatientModel.from_clinical_targets(
        insulin_sensitivity=ISF, target_glucose_mgdl=TARGET,
        auto_carb_factor=True)
    calibration = patient.calibration
    return calibration


@pytest.fixture(scope="module")
def measurements(calibrated_hovorka):
    calibration = calibrated_hovorka
    backends = {
        "hovorka_calibrated": (
            lambda: calibration.build(),
            calibration.basal_insulin_rate,
            calibration.carb_factor or CARB_FACTOR,
        ),
        "hovorka": (
            lambda: HovorkaPatientModel(
                initial_glucose=TARGET, basal_insulin_rate=BASAL,
                insulin_sensitivity=ISF, carb_factor=CARB_FACTOR),
            BASAL, CARB_FACTOR,
        ),
        "bergman": (
            lambda: BergmanPatientModel(
                initial_glucose=TARGET, basal_insulin_rate=BASAL,
                insulin_sensitivity=ISF, carb_factor=CARB_FACTOR),
            BASAL, CARB_FACTOR,
        ),
        "advanced": (
            lambda: AdvancedMetabolicModel(
                initial_glucose=TARGET, basal_insulin_rate=BASAL,
                insulin_sensitivity=ISF, carb_factor=CARB_FACTOR),
            BASAL, CARB_FACTOR,
        ),
        "custom": (
            lambda: CustomPatientModel(
                initial_glucose=TARGET, basal_insulin_rate=BASAL,
                insulin_sensitivity=ISF, carb_factor=CARB_FACTOR),
            BASAL, CARB_FACTOR,
        ),
    }
    return {name: _measure(factory, basal, carb)
            for name, (factory, basal, carb) in backends.items()}


# --------------------------------------------------------------------------
# required bands must hold
# --------------------------------------------------------------------------
@pytest.mark.parametrize("backend", sorted(PATIENT_SUPPORT))
def test_required_bands_are_met(backend, measurements):
    support = PATIENT_SUPPORT[backend]
    measured = measurements[backend]
    failures = []
    for key in support.required_bands:
        value = measured[key]
        band = ACCEPTANCE_BANDS[key]
        if not math.isfinite(value) or not band.contains(value):
            failures.append(
                f"{key} = {value:.4g} {band.unit} outside "
                f"[{band.low:g}, {band.high:g}]")
    assert not failures, f"{backend} fails its own requirements: " + "; ".join(failures)


# --------------------------------------------------------------------------
# out-of-scope claims must still be true
# --------------------------------------------------------------------------
@pytest.mark.parametrize("backend", sorted(PATIENT_SUPPORT))
def test_out_of_scope_claims_have_not_gone_stale(backend, measurements):
    support = PATIENT_SUPPORT[backend]
    measured = measurements[backend]
    stale = []
    for key in support.out_of_scope:
        value = measured[key]
        if math.isfinite(value) and ACCEPTANCE_BANDS[key].contains(value):
            stale.append(f"{key} = {value:.4g} now meets its band")
    assert not stale, (
        f"{backend}: the register is out of date - " + "; ".join(stale)
        + ". Update support.py and docs/PATIENT_MODEL_SUPPORT_NL.md.")


def test_the_calibrated_variant_is_the_only_one_meeting_every_band(measurements):
    complete = {name for name, measured in measurements.items()
                if all(math.isfinite(measured[key]) and within_band(key, measured[key])
                       for key in ACCEPTANCE_BANDS)}
    assert complete == set(supported_backends()), (
        f"measured complete set {sorted(complete)} differs from the declared "
        f"supported set {sorted(supported_backends())}")


def test_plain_hovorka_breaks_the_fasting_band_off_its_operating_point():
    """The plain constructor balances at one sensitivity, not at every one.

    This is what limits the plain backend to its declared operating point, and
    it is the whole reason the calibrated variant exists.
    """
    off_point = 40.0
    plain = measure_fasting_drift(
        lambda: HovorkaPatientModel(
            initial_glucose=TARGET, basal_insulin_rate=BASAL,
            insulin_sensitivity=off_point, carb_factor=CARB_FACTOR),
        BASAL, hours=24.0, dt=5.0)
    assert plain["max_abs_drift_mgdl"] > 30.0

    calibration = HovorkaPatientModel.from_clinical_targets(
        insulin_sensitivity=off_point, target_glucose_mgdl=TARGET,
        auto_carb_factor=False).calibration
    calibrated = measure_fasting_drift(
        lambda: calibration.build(), calibration.basal_insulin_rate,
        hours=24.0, dt=5.0)
    assert within_band("fasting_drift_24h_mgdl",
                       calibrated["max_abs_drift_mgdl"])


def test_calibration_replays_the_patient_it_calibrated(calibrated_hovorka):
    """R8: build() must reproduce the calibrated carbohydrate ratio."""
    calibration = calibrated_hovorka
    assert calibration.carb_factor is not None
    assert calibration.carb_factor != pytest.approx(CARB_FACTOR)
    replayed = calibration.build()
    assert replayed.carb_factor == pytest.approx(calibration.carb_factor)


def test_custom_backend_now_holds_its_fasting_band(measurements):
    """M1/M2: the endogenous production term closed the oldest open defect.

    Until October 2026 a programmed basal acted as a permanent subtraction
    and the fasting run drifted 99.1 mg/dL over 24 hours, ending at 20.9
    mg/dL. This asserts the repaired behaviour; the test below asserts that
    the documented escape hatch still reproduces the old one, so neither
    claim can go stale unnoticed.
    """
    custom = measurements["custom"]
    assert not custom["_aborted"]["fasting"]
    assert math.isfinite(custom["fasting_drift_24h_mgdl"])
    assert custom["fasting_drift_24h_mgdl"] <= 30.0, custom
    assert custom["fasting_min_glucose_mgdl"] >= 70.0, custom


def test_the_documented_escape_hatch_still_reproduces_the_old_behaviour():
    """`endogenous_production_scale=0.0` must keep doing what the docs say."""
    def factory():
        return CustomPatientModel(
            insulin_sensitivity=ISF,
            initial_glucose=TARGET,
            basal_insulin_rate=BASAL,
            basal_glucose_target=TARGET,
            endogenous_production_scale=0.0)

    drift = measure_fasting_drift(factory, BASAL, hours=24.0)
    assert drift["max_abs_drift_mgdl"] > 30.0, drift
