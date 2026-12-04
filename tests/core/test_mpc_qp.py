"""The constrained controller must be the optimum, not a point the loop stopped at.

The substantive claim of this module is uniqueness: a strictly convex quadratic
over a box has exactly one minimiser, so the dose cannot depend on where the
solver started. These tests check that claim directly, by starting it in many
places, and check the optimality certificate rather than trusting convergence.
"""
from __future__ import annotations

import numpy as np
import pytest

from iints.core.control.linear_plant import linearise
from iints.core.control.mpc_qp import (
    build_qp,
    kkt_residual,
    prediction_matrices,
    solve_box_qp,
)
from iints.core.control.synthesis import design_lqr, reduce_to_slowest_poles
from iints.core.patient.hovorka_model import HovorkaPatientModel

STEP, BASAL, HORIZON = 5.0, 0.8, 24


@pytest.fixture(scope="module")
def reduced():
    plant = linearise(HovorkaPatientModel(
        insulin_sensitivity=50.0, initial_glucose=120.0,
        basal_insulin_rate=BASAL, max_glucose_rate_mgdl_per_min=10.0))
    return reduce_to_slowest_poles(plant, keep=3)


@pytest.fixture(scope="module")
def matrices(reduced):
    return prediction_matrices(reduced, STEP, HORIZON)


def _state(reduced, deviation):
    _A, _B, C = reduced.discretise(STEP)
    state = np.zeros(reduced.order)
    state[reduced.order - 1] = deviation / C[reduced.order - 1]
    return state


def test_the_prediction_equals_direct_simulation(reduced, matrices):
    A, B, C = reduced.discretise(STEP)
    state = _state(reduced, 60.0)
    inputs = np.linspace(-5.0, 5.0, HORIZON)

    rolled, simulated = state.copy(), []
    for step in range(HORIZON):
        rolled = np.einsum("ij,j->i", A, rolled) + B * inputs[step]
        simulated.append(float(np.dot(C, rolled)))

    assert np.max(np.abs(matrices.predict(state, inputs)
                         - np.array(simulated))) < 1e-10


def test_the_terminal_state_matrices_agree_with_simulation(reduced, matrices):
    A, B, _C = reduced.discretise(STEP)
    state = _state(reduced, 40.0)
    inputs = np.linspace(2.0, -2.0, HORIZON)

    rolled = state.copy()
    for step in range(HORIZON):
        rolled = np.einsum("ij,j->i", A, rolled) + B * inputs[step]

    predicted = (np.einsum("ij,j->i", matrices.terminal_free, state)
                 + np.einsum("ij,j->i", matrices.terminal_forced, inputs))
    assert np.max(np.abs(predicted - rolled)) < 1e-10


@pytest.mark.parametrize("insulin_weight", [1.0, 100.0, 1000.0])
def test_the_problem_is_strictly_convex(matrices, reduced, insulin_weight):
    problem = build_qp(matrices, _state(reduced, 50.0),
                       basal_u_per_h=BASAL, insulin_weight=insulin_weight)
    assert problem.is_strictly_convex()


def test_the_terminal_cost_keeps_it_convex_and_changes_the_answer(reduced, matrices):
    riccati = design_lqr(reduced, STEP, insulin_weight=100.0).riccati
    state = _state(reduced, 60.0)
    plain = solve_box_qp(build_qp(matrices, state, basal_u_per_h=BASAL))
    terminal = build_qp(matrices, state, basal_u_per_h=BASAL,
                        terminal_cost=riccati)
    assert terminal.is_strictly_convex()
    with_terminal = solve_box_qp(terminal)
    assert with_terminal.kkt_residual < 1e-6
    # It must not be inert: the whole point is that it alters the horizon's
    # myopia, so the first dose has to move.
    assert abs(with_terminal.first_input_mu_per_min
               - plain.first_input_mu_per_min) > 1e-6


@pytest.mark.parametrize("deviation", [-60.0, -20.0, 0.0, 30.0, 90.0])
def test_the_solution_is_certified_optimal(reduced, matrices, deviation):
    problem = build_qp(matrices, _state(reduced, deviation), basal_u_per_h=BASAL)
    solution = solve_box_qp(problem)
    assert solution.kkt_residual < 1e-6
    assert kkt_residual(problem, solution.inputs) == pytest.approx(
        solution.kkt_residual, rel=1e-12)


def test_the_answer_does_not_depend_on_where_the_solver_started(reduced, matrices):
    """Strict convexity, checked rather than asserted."""
    problem = build_qp(matrices, _state(reduced, 70.0), basal_u_per_h=BASAL)
    reference = solve_box_qp(problem)
    rng = np.random.default_rng(11)
    for _ in range(6):
        start = rng.uniform(problem.lower, problem.upper)
        other = solve_box_qp(problem, warm_start=start)
        assert np.max(np.abs(other.inputs - reference.inputs)) < 1e-6
        assert other.objective == pytest.approx(reference.objective, rel=1e-9)


def test_a_low_glucose_puts_the_pump_at_zero_by_itself(reduced, matrices):
    """Suspend emerges from the constraint; it is not a rule bolted on."""
    problem = build_qp(matrices, _state(reduced, -50.0), basal_u_per_h=BASAL)
    solution = solve_box_qp(problem)
    basal_mu = BASAL * 1000.0 / 60.0
    assert solution.first_input_mu_per_min == pytest.approx(-basal_mu, abs=1e-9)
    assert solution.at_lower_bound >= 1
    assert BASAL + solution.first_input_mu_per_min / (1000.0 / 60.0) == \
        pytest.approx(0.0, abs=1e-9)


def test_being_on_target_asks_for_exactly_basal(reduced, matrices):
    solution = solve_box_qp(build_qp(matrices, np.zeros(reduced.order),
                                     basal_u_per_h=BASAL))
    assert solution.first_input_mu_per_min == pytest.approx(0.0, abs=1e-9)


def test_a_longer_horizon_sees_more_of_the_eventual_effect(reduced):
    """The horizon requirement, as a monotone property."""
    seen = []
    for hours in (1, 2, 6, 24):
        steps = int(hours * 60 / STEP)
        built = prediction_matrices(reduced, STEP, steps)
        seen.append(float(built.forced_response[-1].sum()) / reduced.dc_gain)
    assert seen == sorted(seen), seen
    assert seen[0] < 0.01            # one hour sees under one per cent
    assert seen[-1] > 0.70           # a day sees most of it


def test_the_maximum_rate_is_honoured(reduced, matrices):
    problem = build_qp(matrices, _state(reduced, 400.0), basal_u_per_h=BASAL,
                       max_rate_u_per_h=3.0, insulin_weight=1.0)
    solution = solve_box_qp(problem)
    assert solution.at_upper_bound >= 1
    assert np.max(solution.inputs) <= (3.0 - BASAL) * 1000.0 / 60.0 + 1e-9


def test_an_impossible_pump_range_is_refused(reduced, matrices):
    with pytest.raises(ValueError, match="must exceed"):
        build_qp(matrices, np.zeros(reduced.order), basal_u_per_h=1.0,
                 max_rate_u_per_h=0.5)
