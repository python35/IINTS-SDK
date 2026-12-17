"""The research layer must say which of its numbers are guesses.

Three repairs are pinned here:

* every constant that is not traceable to a source is registered in
  ``iints.research.provenance`` and warns once when an absolute result
  depends on it;
* immunosuppression has a cost side, so a run can no longer only represent
  its benefit without saying so;
* the Hovorka backend now refuses glucose below 20 mg/dL by default, like the
  other patient models.
"""
from __future__ import annotations

import warnings

import pytest

from iints.core.patient.hovorka_model import HovorkaPatientModel
from iints.core.patient.models import PatientModelDomainError
from iints.research import provenance as prov
from iints.research.c_peptide import CPeptideModel, CPeptideParameters
from iints.research.stem_cell_transplant import (
    ISLET_FUNCTION_PRESETS,
    StemCellTransplantModel,
    StemCellTransplantParameters,
    mass_fraction_from_islet_equivalents,
)


@pytest.fixture(autouse=True)
def _fresh_warning_state():
    prov.reset_warning_state()
    yield
    prov.reset_warning_state()


def test_every_unsourced_constant_is_registered_with_a_kind():
    kinds = {entry.kind for entry in prov.RESEARCH_PROVENANCE}
    assert kinds <= {"literature", "convention", "assumption", "uncalibrated"}
    assert set(prov.unsourced_names()) == {
        "REFERENCE_BETA_MASS_IEQ_PER_KG",
        "DEFAULT_SHORT_FRACTION",
        "ISLET_FUNCTION_PRESETS['sc_islet_stage6'].first_phase_fraction",
        "potentiation_gain_per_mgdl",
        "immunosuppression_effect",
    }
    for entry in prov.RESEARCH_PROVENANCE:
        assert entry.note.strip(), entry.name
        assert entry.module.startswith("iints.research"), entry.name


def test_an_unregistered_constant_cannot_be_flagged():
    """A warning may only name a constant that is also documented."""
    with pytest.raises(KeyError):
        prov.warn_unsourced("not_a_registered_constant")


def test_ieq_conversion_warns_on_the_convention_it_uses():
    with pytest.warns(prov.UnsourcedConstantWarning, match="REFERENCE_BETA_MASS"):
        mass_fraction_from_islet_equivalents(10000.0)


def test_an_explicit_reference_mass_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", prov.UnsourcedConstantWarning)
        assert mass_fraction_from_islet_equivalents(
            10000.0, reference_ieq_per_kg=12000.0) == pytest.approx(10000.0 / 12000.0)


def test_each_constant_warns_only_once_per_process():
    with pytest.warns(prov.UnsourcedConstantWarning):
        mass_fraction_from_islet_equivalents(5000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", prov.UnsourcedConstantWarning)
        mass_fraction_from_islet_equivalents(5000.0)


def test_absolute_c_peptide_warns_about_the_unsourced_split():
    with pytest.warns(prov.UnsourcedConstantWarning, match="DEFAULT_SHORT_FRACTION"):
        CPeptideModel()


def test_a_declared_short_fraction_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", prov.UnsourcedConstantWarning)
        CPeptideModel(CPeptideParameters(short_fraction=0.70))


def test_the_stage6_preset_warns_that_its_deficit_is_an_assumption():
    depth = ISLET_FUNCTION_PRESETS["sc_islet_stage6"]["first_phase_fraction"]
    with pytest.warns(prov.UnsourcedConstantWarning, match="sc_islet_stage6"):
        StemCellTransplantModel(
            StemCellTransplantParameters(first_phase_fraction=depth))


def test_immunosuppression_without_its_costs_says_so():
    with pytest.warns(prov.UnsourcedConstantWarning, match="immunosuppression_effect"):
        StemCellTransplantModel(
            StemCellTransplantParameters(immunosuppression_effect=0.6))


def test_immunosuppression_with_declared_costs_is_silent_about_it():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        StemCellTransplantModel(StemCellTransplantParameters(
            immunosuppression_effect=0.6,
            immunosuppression_beta_toxicity_per_min=2.0e-5,
            immunosuppression_secretory_impairment=0.3))
    assert not [w for w in caught
                if "immunosuppression_effect is an" in str(w.message)]


def _graft_after(days: float, **changes) -> tuple[float, float]:
    """Run a graft at a fixed glucose and report mass and effective mass."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", prov.UnsourcedConstantWarning)
        model = StemCellTransplantModel(StemCellTransplantParameters(**changes))
        step = None
        for _ in range(int(days * 24 * 6)):
            step = model.step(glucose_mgdl=140.0, dt_minutes=10.0)
    return float(step.state.functional_mass), float(step.effective_beta_mass)


def test_beta_toxicity_costs_graft_mass():
    protected, _ = _graft_after(14.0, immunosuppression_effect=0.6)
    toxic, _ = _graft_after(14.0, immunosuppression_effect=0.6,
                            immunosuppression_beta_toxicity_per_min=2.0e-5)
    assert toxic < protected, (toxic, protected)


def test_secretory_impairment_costs_function_but_not_mass():
    mass, effective = _graft_after(14.0, immunosuppression_effect=0.6)
    mass_impaired, effective_impaired = _graft_after(
        14.0, immunosuppression_effect=0.6,
        immunosuppression_secretory_impairment=0.3)
    assert mass_impaired == pytest.approx(mass, rel=1e-9)
    assert effective_impaired < effective


def test_the_costs_default_to_zero_so_old_runs_are_unchanged():
    defaults = StemCellTransplantParameters()
    assert defaults.immunosuppression_beta_toxicity_per_min == 0.0
    assert defaults.immunosuppression_secretory_impairment == 0.0


def test_hovorka_now_refuses_impossible_glucose_by_default():
    patient = HovorkaPatientModel(initial_glucose=120.0)
    assert patient.min_glucose_mgdl == 20.0
    with pytest.raises(PatientModelDomainError):
        for _ in range(600):
            patient.update(5.0, 2.0, 0.0)


def test_the_old_floor_is_still_reachable_on_purpose():
    patient = HovorkaPatientModel(initial_glucose=120.0, min_glucose_mgdl=0.0)
    assert patient.min_glucose_mgdl == 0.0
