import numpy as np
import pytest

from iints.core.patient.bergman_model import BergmanPatientModel
from iints.core.patient.advanced_metabolic_model import AdvancedMetabolicModel


@pytest.mark.parametrize("model_type", [BergmanPatientModel, AdvancedMetabolicModel])
def test_bergman_accepts_graft_plasma_input_without_changing_sc_depots(model_type):
    control = model_type(initial_glucose=140)
    graft = model_type(initial_glucose=140)
    control.update(5, 0.0, endogenous_plasma_insulin_units=0.0)
    graft.update(5, 0.0, endogenous_plasma_insulin_units=0.05)
    control_state = control.get_state()["ode_state"]
    graft_state = graft.get_state()["ode_state"]
    assert graft_state[2] > control_state[2]
    np.testing.assert_allclose(graft_state[6:8], control_state[6:8], atol=1e-7)


@pytest.mark.parametrize("dose", [-1.0, float("nan"), float("inf")])
def test_bergman_rejects_invalid_endogenous_plasma_input(dose):
    with pytest.raises(ValueError, match="endogenous_plasma_insulin_units"):
        BergmanPatientModel().update(5, 0.0, endogenous_plasma_insulin_units=dose)
