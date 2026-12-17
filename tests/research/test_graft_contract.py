"""Regression tests for the research graft model contract (G1-G6).

Each test fixes one property that was measured before and after the change, so
a release can fail on the graft layer instead of silently drifting:

G1  the graft mass has a unit and a defensible secretion scale
G2  secretion is biphasic and a first-phase deficit is separable
G3  C-peptide is reported, equimolar, and kinetically self-consistent
G4  one row per integrated interval, no inclusive endpoint
G5  endogenous plasma insulin enters as a rate, not as a state jump
G6  the reported trajectory does not depend on the reporting interval
"""
from __future__ import annotations

import numpy as np
import pytest

from iints.core.patient.bergman_model import BergmanPatientModel
from iints.research.c_peptide import (CPEPTIDE_PMOL_PER_INSULIN_UNIT, CPeptideModel,
                                      CPeptideParameters)
from iints.research.stem_cell_transplant import (
    ISLET_FUNCTION_PRESETS, REFERENCE_BETA_MASS_IEQ_PER_KG, StemCellTransplantModel,
    StemCellTransplantParameters, mass_fraction_from_islet_equivalents,
    run_stem_cell_transplant_simulation)

MEALS = ({"start_time": 60, "value": 60.0},)


def _run(step: int, duration: int = 180, coupling: float | None = 1.0):
    return run_stem_cell_transplant_simulation(
        duration_minutes=duration,
        time_step_minutes=step,
        initial_glucose=140.0,
        parameters=StemCellTransplantParameters(
            placement="portal", initial_cell_mass=1.0,
            initial_maturation_fraction=0.8),
        meal_schedule=MEALS,
        basal_insulin_units_per_hour=0.0,
        max_coupling_step_minutes=coupling,
    )


# ------------------------------------------------------------------- G4 and G6
def test_rows_cover_the_requested_horizon_exactly():
    for step in (1, 5, 15):
        frame = _run(step)
        assert len(frame) == 180 // step
        assert frame.interval_end_minutes.iloc[-1] == pytest.approx(180.0)
        assert frame.time_minutes.iloc[0] == pytest.approx(0.0)
        starts = frame.time_minutes.values
        ends = frame.interval_end_minutes.values
        assert np.allclose(ends[:-1], starts[1:])


def test_reported_trajectory_is_independent_of_the_reporting_interval():
    reference = _run(1)
    for step in (5, 15):
        frame = _run(step)
        interpolated = np.interp(frame.interval_end_minutes.values,
                                 reference.interval_end_minutes.values,
                                 reference.glucose_mgdl.values)
        assert np.max(np.abs(frame.glucose_mgdl.values - interpolated)) < 1e-6
        assert frame.secreted_insulin_units.sum() == pytest.approx(
            reference.secreted_insulin_units.sum(), rel=1e-9)


def test_one_step_per_row_mode_stays_available_and_is_step_dependent():
    reference = _run(1, coupling=None)
    coarse = _run(15, coupling=None)
    interpolated = np.interp(coarse.interval_end_minutes.values,
                             reference.interval_end_minutes.values,
                             reference.glucose_mgdl.values)
    deviation = np.max(np.abs(coarse.glucose_mgdl.values - interpolated))
    assert deviation > 1e-3          # documented cost of the faster mode


def test_coupling_step_must_be_positive():
    with pytest.raises(ValueError):
        _run(5, coupling=0.0)


# ------------------------------------------------------------------------ G5
def test_endogenous_plasma_insulin_enters_as_a_rate():
    """One unit over ten minutes must equal ten portions of a tenth.

    The glucose-rate guard is switched off deliberately. It is calibrated for
    subcutaneous delivery, where absorption spreads a unit over roughly an
    hour; the endogenous path models secretion straight into plasma, so a whole
    unit in ten minutes legitimately moves glucose faster than that limit
    allows. Measured: 2.96 mg/dL/min downward with the production suppression
    of R4 active, against 0.14 mg/dL/min with it switched off - the difference
    is the suppression doing its job, not a domain violation.
    """
    coarse = BergmanPatientModel(initial_glucose=120.0, basal_insulin_rate=0.0,
                                 max_glucose_rate_mgdl_per_min=0.0)
    coarse.update(time_step=10.0, delivered_insulin=0.0,
                  endogenous_plasma_insulin_units=1.0)
    fine = BergmanPatientModel(initial_glucose=120.0, basal_insulin_rate=0.0,
                               max_glucose_rate_mgdl_per_min=0.0)
    for _ in range(10):
        fine.update(time_step=1.0, delivered_insulin=0.0,
                    endogenous_plasma_insulin_units=0.1)
    coarse_insulin = coarse.get_patient_state()["plasma_insulin_mU_L"]
    fine_insulin = fine.get_patient_state()["plasma_insulin_mU_L"]
    assert coarse_insulin == pytest.approx(fine_insulin, rel=0.02)
    assert coarse_insulin > 0.0


def test_endogenous_plasma_insulin_rejects_invalid_values():
    patient = BergmanPatientModel(initial_glucose=120.0)
    for value in (-1.0, float("nan")):
        with pytest.raises(ValueError):
            patient.update(time_step=5.0, delivered_insulin=0.0,
                           endogenous_plasma_insulin_units=value)


def test_endogenous_plasma_insulin_defaults_to_zero():
    with_input = BergmanPatientModel(initial_glucose=120.0, basal_insulin_rate=0.0)
    without = BergmanPatientModel(initial_glucose=120.0, basal_insulin_rate=0.0)
    with_input.update(time_step=5.0, delivered_insulin=0.0,
                      endogenous_plasma_insulin_units=0.0)
    without.update(time_step=5.0, delivered_insulin=0.0)
    assert (with_input.get_patient_state()["plasma_insulin_mU_L"]
            == pytest.approx(without.get_patient_state()["plasma_insulin_mU_L"]))


# ------------------------------------------------------------------------ G1
def test_reference_mass_secretes_a_defensible_basal_amount():
    parameters = StemCellTransplantParameters(body_weight_kg=70.0)
    ceiling = parameters.effective_max_secretion_units_per_min
    # The sigmoid sits at one half at the glucose threshold, so basal
    # secretion is half the ceiling.
    basal_per_day = ceiling / 2.0 * 1440.0
    assert basal_per_day / 70.0 == pytest.approx(0.30, rel=1e-9)
    assert 0.2 <= basal_per_day / 70.0 <= 0.4      # reported adult basal range


def test_secretion_scale_follows_body_weight():
    light = StemCellTransplantParameters(body_weight_kg=35.0)
    heavy = StemCellTransplantParameters(body_weight_kg=70.0)
    assert (heavy.effective_max_secretion_units_per_min
            == pytest.approx(2.0 * light.effective_max_secretion_units_per_min))


def test_explicit_secretion_override_wins():
    parameters = StemCellTransplantParameters(max_secretion_units_per_min=0.006)
    assert parameters.effective_max_secretion_units_per_min == pytest.approx(0.006)


def test_islet_equivalent_dose_maps_to_a_mass_fraction():
    assert mass_fraction_from_islet_equivalents(
        REFERENCE_BETA_MASS_IEQ_PER_KG) == pytest.approx(1.0)
    clinical = mass_fraction_from_islet_equivalents(10000.0)
    assert 0.0 < clinical < 1.0
    with pytest.raises(ValueError):
        mass_fraction_from_islet_equivalents(-1.0)


# ------------------------------------------------------------------------ G3
def test_c_peptide_rate_constants_reproduce_the_requested_half_lives():
    parameters = CPeptideParameters(body_weight_kg=70.0, height_cm=170.0,
                                    age_years=35.0)
    model = CPeptideModel(parameters)
    fast, slow = model.verify_half_lives()
    assert fast == pytest.approx(parameters.effective_short_half_life_minutes,
                                 rel=1e-9)
    assert slow == pytest.approx(parameters.effective_long_half_life_minutes,
                                 rel=1e-9)


def test_c_peptide_long_half_life_follows_the_age_regression():
    young = CPeptideParameters(age_years=20.0)
    old = CPeptideParameters(age_years=60.0)
    assert (old.effective_long_half_life_minutes
            - young.effective_long_half_life_minutes) == pytest.approx(0.14 * 40.0)


def test_c_peptide_steady_state_matches_the_integrated_solution():
    model = CPeptideModel(CPeptideParameters())
    rate_units_per_min = 0.015
    target = model.steady_state_pmol_l(rate_units_per_min)
    for _ in range(4000):
        model.step(rate_units_per_min, 1.0)
    assert model.plasma_pmol_l == pytest.approx(target, rel=1e-3)


def test_c_peptide_is_equimolar_with_secreted_insulin():
    assert CPEPTIDE_PMOL_PER_INSULIN_UNIT == pytest.approx(6000.0)
    model = CPeptideModel(CPeptideParameters())
    model.step(1.0, 1.0)
    # After one minute the central compartment cannot hold more than the
    # amount secreted, and it must hold a measurable part of it.
    secreted_pmol = CPEPTIDE_PMOL_PER_INSULIN_UNIT
    central_pmol = model.plasma_pmol_l * CPeptideParameters(
    ).effective_distribution_volume_l
    assert 0.0 < central_pmol < secreted_pmol


def test_graft_reports_a_plausible_fasting_c_peptide():
    frame = run_stem_cell_transplant_simulation(
        duration_minutes=480, time_step_minutes=5, initial_glucose=120.0,
        parameters=StemCellTransplantParameters(
            placement="portal", initial_cell_mass=1.0,
            initial_maturation_fraction=1.0),
        basal_insulin_units_per_hour=0.0)
    fasting = frame[frame.time_minutes >= 240].c_peptide_pmol_l
    # Reported fasting C-peptide without diabetes spans roughly
    # 300-900 pmol/L; a reference mass should land inside that order.
    assert 150.0 < fasting.mean() < 1200.0


def test_absent_graft_reports_no_c_peptide():
    frame = run_stem_cell_transplant_simulation(
        duration_minutes=120, time_step_minutes=5, initial_glucose=140.0,
        parameters=StemCellTransplantParameters(initial_cell_mass=0.0),
        basal_insulin_units_per_hour=0.0)
    assert frame.c_peptide_pmol_l.max() == pytest.approx(0.0)
    assert frame.secreted_insulin_units.sum() == pytest.approx(0.0)


# ------------------------------------------------------------------------ G2
def _ramp_response(preset: str, dt: float = 1.0, minutes: int = 180):
    parameters = StemCellTransplantParameters(
        placement="portal", initial_cell_mass=1.0,
        initial_maturation_fraction=1.0,
        body_weight_kg=70.0).with_islet_function(preset)
    graft = StemCellTransplantModel(parameters=parameters)
    records = []
    for minute in np.arange(0.0, minutes, dt):
        if minute < 60.0:
            glucose = 90.0
        elif minute < 70.0:
            glucose = 90.0 + 18.0 * (minute - 60.0)
        else:
            glucose = 270.0
        step = graft.step(float(glucose), float(dt))
        records.append((minute + dt, step.first_phase_units / dt,
                        step.second_phase_units / dt))
    return np.array(records)


def test_first_phase_is_transient_and_self_limiting():
    response = _ramp_response("primary_islet")
    early = response[(response[:, 0] > 60.0) & (response[:, 0] <= 80.0), 1]
    late = response[response[:, 0] >= 150.0, 1]
    assert early.max() > 0.0
    assert late.max() < 0.01 * early.max()


def test_second_phase_follows_the_glucose_level():
    response = _ramp_response("primary_islet")
    fasting = response[response[:, 0] <= 60.0, 2]
    plateau = response[response[:, 0] >= 150.0, 2]
    assert plateau.mean() > 1.5 * fasting.mean()


def test_first_phase_deficit_is_separable_from_the_second_phase():
    primary = _ramp_response("primary_islet")
    stage6 = _ramp_response("sc_islet_stage6")
    window = slice(None)
    early_primary = primary[(primary[:, 0] > 60.0) & (primary[:, 0] <= 90.0), 1].max()
    early_stage6 = stage6[(stage6[:, 0] > 60.0) & (stage6[:, 0] <= 90.0), 1].max()
    late_primary = primary[primary[:, 0] >= 150.0, 2][window].mean()
    late_stage6 = stage6[stage6[:, 0] >= 150.0, 2][window].mean()
    expected = ISLET_FUNCTION_PRESETS["sc_islet_stage6"]["first_phase_fraction"]
    assert early_stage6 / early_primary == pytest.approx(expected, abs=0.1)
    assert late_stage6 / late_primary == pytest.approx(1.0, abs=0.02)


def test_unknown_islet_preset_is_rejected():
    with pytest.raises(ValueError):
        StemCellTransplantParameters().with_islet_function("does_not_exist")


def test_first_phase_fraction_is_bounded():
    with pytest.raises(ValueError):
        StemCellTransplantParameters(first_phase_fraction=1.5)
