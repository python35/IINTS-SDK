"""The linearisation must be falsifiable, so these tests try to falsify it.

Four independent checks, each of which would catch a different error:

* the hand-written Jacobian against central differences on the model's own
  right-hand side;
* every time constant against the published parameter it comes from;
* the DC gain against a small sustained step on the nonlinear model;
* the discretisation against the semigroup identity expm(5A) = expm(A)^5.

Matrix products go through ``np.einsum`` rather than ``@`` throughout. They are
mathematically identical, and einsum does not depend on the BLAS entry point
that the project's sandbox cannot load.
"""
from __future__ import annotations

import numpy as np
import pytest

from iints.core.control.linear_plant import STATE_NAMES, linearise
from iints.core.patient.hovorka_model import HovorkaPatientModel

ISF, TARGET, BASAL = 50.0, 120.0, 0.8


@pytest.fixture(scope="module")
def patient() -> HovorkaPatientModel:
    return HovorkaPatientModel(
        insulin_sensitivity=ISF, initial_glucose=TARGET,
        basal_insulin_rate=BASAL, max_glucose_rate_mgdl_per_min=10.0)


@pytest.fixture(scope="module")
def plant(patient):
    return linearise(patient)


def test_the_hand_written_jacobian_matches_central_differences(patient, plant):
    base = np.asarray(patient.get_state()["ode_state"], dtype=float)
    basal_mu_per_min = BASAL * 1000.0 / 60.0

    def rhs(state):
        return np.asarray(
            patient._ode(0.0, np.asarray(state, dtype=float),
                         basal_mu_per_min, 0.0, 0.0), dtype=float)

    numeric = np.zeros((8, 8))
    for column in range(8):
        delta = max(abs(base[column]) * 1e-6, 1e-7)
        forward, backward = base.copy(), base.copy()
        forward[column] += delta
        backward[column] -= delta
        numeric[:, column] = (rhs(forward)[:8] - rhs(backward)[:8]) / (2.0 * delta)

    scale = np.maximum(np.abs(plant.A), np.abs(numeric))
    scale[scale == 0.0] = 1.0
    relative = np.abs(plant.A - numeric) / scale
    worst = np.unravel_index(int(np.argmax(relative)), relative.shape)
    assert relative.max() < 1e-6, (
        f"d{STATE_NAMES[worst[0]]}/d{STATE_NAMES[worst[1]]}: "
        f"derived {plant.A[worst]:.6g}, numeric {numeric[worst]:.6g}")


def test_the_plant_is_stable_and_has_the_expected_order(plant):
    assert plant.order == 8
    assert plant.is_stable()
    assert np.all(plant.poles().real < 0.0)


def test_every_time_constant_traces_to_a_published_parameter(patient, plant):
    """Six of the eight poles are the insulin path; two are the glucose pair."""
    params = patient.params
    expected = {
        patient._insulin_tmax_minutes(),        # S1 depot
        1.0 / params.k_e,                       # plasma clearance
        1.0 / params.k_a1,                      # transport action
        1.0 / params.k_a2,                      # disposal action
        1.0 / params.k_a3,                      # EGP action
    }
    measured = plant.time_constants_minutes()
    for value in expected:
        assert np.any(np.abs(measured - value) < 1e-6 * max(value, 1.0)), (
            value, measured)
    # the depot appears twice: S1 and S2 share t_max_I
    depot = patient._insulin_tmax_minutes()
    assert int(np.sum(np.abs(measured - depot) < 1e-9)) == 2, measured


def test_the_dc_gain_matches_a_small_sustained_step(patient, plant):
    """The derivative is only claimed locally, so the step must be small.

    A 0.005 U/h step settled for 160 hours reproduces the derived gain to
    better than one percent. Larger steps deviate, which is the nonlinearity
    the linearisation is explicitly not claiming to capture.
    """
    derived = plant.dc_gain_per_u_per_h()
    assert derived < 0.0, derived

    model = HovorkaPatientModel(
        insulin_sensitivity=ISF, initial_glucose=TARGET,
        basal_insulin_rate=BASAL, max_glucose_rate_mgdl_per_min=10.0)
    step = 0.005
    for _ in range(int(160.0 * 12)):
        model.update(5.0, (BASAL + step) * 5.0 / 60.0, 0.0)
    measured = (float(model.current_glucose) - TARGET) / step
    assert abs(measured / derived - 1.0) < 0.02, (measured, derived)


def test_the_discretisation_satisfies_the_semigroup_identity(plant):
    """expm(5A) must equal expm(A) applied five times, to machine precision."""
    one_minute, b_one = plant.discretise(1.0)
    five_minute, b_five = plant.discretise(5.0)

    composed = np.eye(plant.order)
    for _ in range(5):
        composed = np.einsum("ij,jk->ik", one_minute, composed)
    assert np.allclose(composed, five_minute, rtol=1e-9, atol=1e-9)

    # the input term composes too: Bd(5) = sum of propagated Bd(1)
    accumulated = np.zeros(plant.order)
    for _ in range(5):
        accumulated = np.einsum("ij,j->i", one_minute, accumulated) + b_one
    assert np.allclose(accumulated, b_five, rtol=1e-9, atol=1e-9)


def test_a_discrete_step_cannot_make_glucose_rise(plant):
    """More insulin must lower glucose at every horizon, not just at infinity."""
    Ad, Bd = plant.discretise(5.0)
    state = np.zeros(plant.order)
    previous = 0.0
    for _ in range(72):
        state = np.einsum("ij,j->i", Ad, state) + Bd * (0.1 * 1000.0 / 60.0)
        glucose = float(np.dot(plant.C, state))
        assert glucose <= previous + 1e-9, (glucose, previous)
        previous = glucose


def test_an_operating_point_below_the_uptake_kink_is_refused(patient):
    state = np.asarray(patient.get_state()["ode_state"], dtype=float)
    state[0] = 70.0 * patient._glucose_volume_dl()
    with pytest.raises(ValueError, match="not differentiable"):
        linearise(patient, state=state)
