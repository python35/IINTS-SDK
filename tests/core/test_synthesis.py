"""The optimal feedback must satisfy its own equations, not merely run.

Checks: the Riccati solution plugged back into the equation, the structural
obstruction that forces the disturbance into the estimator rather than the
cost, monotonicity of the closed loop in the insulin price, exact disturbance
cancellation, and the saturation boundary that ``u >= 0`` imposes.
"""
from __future__ import annotations

import numpy as np
import pytest

from iints.core.control.linear_plant import linearise
from iints.core.control.synthesis import (
    closed_loop_response,
    design_estimator,
    design_lqr,
    reduce_to_slowest_poles,
    solve_dare,
    steady_state_target,
)
from iints.core.patient.hovorka_model import HovorkaPatientModel

ISF, TARGET, BASAL, STEP = 50.0, 120.0, 0.8, 5.0


@pytest.fixture(scope="module")
def plant():
    return linearise(HovorkaPatientModel(
        insulin_sensitivity=ISF, initial_glucose=TARGET,
        basal_insulin_rate=BASAL, max_glucose_rate_mgdl_per_min=10.0))


@pytest.fixture(scope="module")
def reduced(plant):
    return reduce_to_slowest_poles(plant, keep=3)


def test_the_reduction_preserves_the_dc_gain_exactly(plant, reduced):
    assert reduced.dc_gain == pytest.approx(plant.dc_gain(), rel=1e-15)
    assert reduced.order == 3
    assert len(reduced.discarded_minutes) == 5


def test_the_riccati_solution_satisfies_its_own_equation(reduced):
    A, B, C = reduced.discretise(STEP)[0], reduced.discretise(STEP)[1], None
    Q = np.outer(reduced.discretise(STEP)[2], reduced.discretise(STEP)[2])
    R = 1.0
    P, iterations = solve_dare(A, B, Q, R)
    assert iterations > 0

    PA = np.einsum("ij,jk->ik", P, A)
    PB = np.einsum("ij,j->i", P, B)
    bracket = R + float(np.dot(B, PB))
    residual = (np.einsum("ji,jk->ik", A, PA)
                - np.outer(np.einsum("ji,j->i", A, PB),
                           np.einsum("i,ik->k", PB, A)) / bracket
                + Q - P)
    assert np.max(np.abs(residual)) < 1e-6 * max(1.0, float(np.max(np.abs(P))))


def test_an_integrating_disturbance_in_the_cost_has_no_stabilising_solution(reduced):
    """The obstruction that sends the disturbance to the estimator.

    A disturbance is uncontrollable by construction and sits at z = 1, so the
    Riccati recursion cannot converge. This pins the reason, because the
    tempting fix is to put it in the cost anyway.
    """
    Ad, Bd, Cd = reduced.discretise(STEP)
    order = reduced.order
    A = np.zeros((order + 1, order + 1))
    A[:order, :order] = Ad
    A[:order, order] = Bd
    A[order, order] = 1.0
    B = np.concatenate([Bd, [0.0]])
    C = np.concatenate([Cd, [0.0]])
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_dare(A, B, np.outer(C, C), 1.0, max_iterations=4000)


@pytest.mark.parametrize("insulin_weight", [1.0, 10.0, 100.0, 1000.0])
def test_the_closed_loop_is_stable_at_every_price(reduced, insulin_weight):
    design = design_lqr(reduced, STEP, insulin_weight=insulin_weight)
    assert design.is_stable()
    assert design.spectral_radius() < 1.0
    assert np.all(design.gain > 0.0), design.gain


def test_pricing_insulin_higher_slows_the_loop_monotonically(reduced):
    weights = [1.0, 10.0, 100.0, 1000.0]
    taus = [design_lqr(reduced, STEP, insulin_weight=w)
            .dominant_time_constant_minutes(STEP) for w in weights]
    assert taus == sorted(taus), taus
    assert taus[0] < 60.0 < taus[-1]


def test_a_constant_disturbance_is_cancelled_exactly(reduced):
    for disturbance in (-5.0, 0.0, 2.0, 11.0):
        _state, control = steady_state_target(
            reduced, STEP, setpoint_deviation_mgdl=0.0,
            disturbance_mu_per_min=disturbance)
        assert control == pytest.approx(-disturbance, abs=1e-12)


def test_the_target_holds_a_nonzero_setpoint(reduced):
    state, control = steady_state_target(
        reduced, STEP, setpoint_deviation_mgdl=-20.0, disturbance_mu_per_min=0.0)
    _Ad, _Bd, Cd = reduced.discretise(STEP)
    assert float(np.dot(Cd, state)) == pytest.approx(-20.0, rel=1e-9)
    assert control > 0.0           # lowering glucose needs more insulin


def test_the_nominal_response_settles_without_large_undershoot(reduced):
    design = design_lqr(reduced, STEP, insulin_weight=10.0)
    trace = closed_loop_response(reduced, design, STEP, 144,
                                 initial_deviation_mgdl=60.0)
    assert abs(trace[-1]) < 1.0, trace[-1]
    assert trace.min() > -0.1 * 60.0, trace.min()


def test_the_estimator_gain_has_the_sign_the_plant_implies(reduced):
    """Glucose falls with insulin, so a high reading implies a negative
    input-equivalent disturbance."""
    gain = design_estimator(reduced, STEP)
    assert len(gain) == reduced.order + 1
    assert np.all(gain < 0.0), gain


def test_a_cheaper_pump_saturates_sooner(reduced):
    """``u >= 0`` bounds how far below target the linear law still applies."""
    basal_mu_per_min = BASAL * 1000.0 / 60.0
    boundaries = []
    for insulin_weight in (1.0, 10.0, 100.0):
        design = design_lqr(reduced, STEP, insulin_weight=insulin_weight)
        _Ad, _Bd, Cd = reduced.discretise(STEP)

        def command(deviation: float) -> float:
            state = np.zeros(reduced.order)
            state[reduced.order - 1] = deviation / Cd[reduced.order - 1]
            return -float(np.dot(design.gain, state))

        low, high = -400.0, 0.0
        for _ in range(60):
            middle = 0.5 * (low + high)
            if command(middle) < -basal_mu_per_min:
                low = middle
            else:
                high = middle
        boundaries.append(0.5 * (low + high))

    # Pricing insulin higher moves the boundary further below target, so the
    # sequence decreases: an aggressive loop saturates almost immediately.
    assert boundaries == sorted(boundaries, reverse=True), boundaries
    assert boundaries[0] > -10.0, boundaries
    assert boundaries[-1] < -20.0, boundaries
