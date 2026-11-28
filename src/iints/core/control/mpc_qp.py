"""Predictive control as a strictly convex quadratic programme.

Part 3 produced an optimal feedback law whose validity ended where the pump
saturated: an insulin pump can add insulin but never take it back, so a law
derived without that constraint only describes the loop while the commanded
rate happens to stay non-negative. For an aggressive weighting that is a band
of two millgrams per decilitre around the target.

This module puts the constraint inside the problem instead of outside it, and
the pay-off is that the resulting optimisation has a **provably unique**
solution rather than a solution found by search.

The prediction
--------------
Over a horizon of ``N`` steps the reduced model gives the stacked outputs

    y = Phi x0 + Gamma u

with ``Phi`` the free response (rows ``C A^k``) and ``Gamma`` the lower
triangular Toeplitz matrix of step responses (``Gamma[i, j] = C A^(i-j-1) B``).
Both are built once per design; neither depends on the state.

The cost
--------
Penalising the tracking error and the deviation of the delivery rate from
basal,

    J(u) = (y - r)' Qy (y - r) + (u - u_s)' Ru (u - u_s)

substituting the prediction and dropping the constant term gives a quadratic
form in the decision variable alone::

    J(u) = 1/2 u' H u + f' u + const
    H    = 2 (Gamma' Qy Gamma + Ru)
    f    = 2 Gamma' Qy (Phi x0 - r) - 2 Ru u_s

Why the solution is unique
--------------------------
``Gamma' Qy Gamma`` is positive semi-definite for any horizon, and ``Ru`` is a
positive multiple of the identity whenever insulin carries a nonzero price.
Their sum is therefore **positive definite**, so ``J`` is strictly convex. On
the convex feasible box this gives one global minimum and no local ones: the
answer does not depend on an initial guess, on a line search, or on how long
the solver is allowed to run. That is the substantive difference from the
sequential-quadratic search the existing MPC performs on the nonlinear model,
which can return different doses for the same input depending on its starting
point.

The constraint
--------------
The decision variable is the deviation from basal in mU/min, so a pump that
cannot deliver less than nothing and no more than ``max_rate`` imposes

    -basal <= u_k <= max_rate - basal

for every step of the horizon. These are **box** constraints: separable, one
per variable. That is what makes the problem tractable without a general
solver, because cyclic coordinate descent with exact per-coordinate
minimisation converges on a strictly convex quadratic over a box, and each
coordinate step is a division by ``H[i, i] > 0`` - no matrix inverse anywhere.

The certificate
---------------
A returned vector is not trusted because the loop stopped. For a box
constrained problem the first-order conditions are exactly

    u = Pi_[l,h]( u - grad J(u) )

where ``Pi`` is the projection onto the box, so the infinity norm of the
difference between the two sides is zero if and only if ``u`` is the optimum.
:func:`kkt_residual` returns that number and :class:`QPSolution` carries it,
so every dose this controller issues comes with a measurable statement of how
close to optimal it is.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .synthesis import ReducedModel

__all__ = [
    "PredictionMatrices",
    "BoxQP",
    "QPSolution",
    "prediction_matrices",
    "build_qp",
    "solve_box_qp",
    "kkt_residual",
]

UNITS_PER_HOUR_TO_MU_PER_MIN = 1000.0 / 60.0


def _mm(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Matrix/vector product via einsum.

    The BLAS entry point behind ``numpy``'s 2-D ``@`` does not load in every
    environment this package is exercised in; ``einsum`` computes the identical
    quantity through a different path.
    """
    if right.ndim == 1:
        return np.einsum("ij,j->i", left, right)
    return np.einsum("ij,jk->ik", left, right)


@dataclass(frozen=True)
class PredictionMatrices:
    """Free and forced response of the reduced model over a horizon."""

    free_response: np.ndarray        # Phi, (horizon, order)
    forced_response: np.ndarray      # Gamma, (horizon, horizon)
    terminal_free: np.ndarray        # A^N, (order, order)
    terminal_forced: np.ndarray      # [A^(N-1)B ... B], (order, horizon)
    horizon: int
    dt_minutes: float
    dc_gain: float

    def predict(self, state: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        """Output deviations over the horizon for a given input sequence."""
        return _mm(self.free_response, state) + _mm(self.forced_response, inputs)


def prediction_matrices(reduced: ReducedModel, dt_minutes: float,
                        horizon: int) -> PredictionMatrices:
    """Build ``Phi`` and ``Gamma`` once for a given model and horizon."""
    if horizon < 1:
        raise ValueError("horizon must be at least one step")
    A, B, C = reduced.discretise(dt_minutes)
    order = reduced.order

    free = np.empty((horizon, order), dtype=float)
    markov = np.empty(horizon, dtype=float)

    row = C.copy()                       # becomes C A^(step+1) inside the loop
    carried = B.copy()                   # A^step B
    for step in range(horizon):
        row = _mm(row.reshape(1, -1), A).reshape(-1)
        free[step, :] = row
        markov[step] = float(np.dot(C, carried))
        carried = _mm(A, carried)

    forced = np.zeros((horizon, horizon), dtype=float)
    for i in range(horizon):
        for j in range(i + 1):
            forced[i, j] = markov[i - j]

    # Terminal state: x_N = A^N x0 + sum_j A^(N-1-j) B u_j
    terminal_free = np.eye(order, dtype=float)
    for _ in range(horizon):
        terminal_free = _mm(A, terminal_free)
    terminal_forced = np.empty((order, horizon), dtype=float)
    column = B.copy()                    # A^0 B, the last column
    for j in range(horizon - 1, -1, -1):
        terminal_forced[:, j] = column
        column = _mm(A, column)

    return PredictionMatrices(free_response=free, forced_response=forced,
                              terminal_free=terminal_free,
                              terminal_forced=terminal_forced,
                              horizon=horizon, dt_minutes=float(dt_minutes),
                              dc_gain=float(reduced.dc_gain))


@dataclass(frozen=True)
class BoxQP:
    """``min 1/2 u' H u + f' u`` subject to ``lower <= u <= upper``."""

    hessian: np.ndarray
    linear: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def objective(self, inputs: np.ndarray) -> float:
        return float(0.5 * np.dot(inputs, _mm(self.hessian, inputs))
                     + np.dot(self.linear, inputs))

    def gradient(self, inputs: np.ndarray) -> np.ndarray:
        return _mm(self.hessian, inputs) + self.linear

    def project(self, inputs: np.ndarray) -> np.ndarray:
        return np.minimum(np.maximum(inputs, self.lower), self.upper)

    def is_strictly_convex(self, tolerance: float = 0.0) -> bool:
        """Positive definiteness, read off the eigenvalues of the Hessian."""
        return float(np.min(np.real(np.linalg.eigvals(self.hessian)))) > tolerance


def build_qp(matrices: PredictionMatrices, state: np.ndarray, *,
             setpoint_deviation_mgdl: float = 0.0,
             disturbance_mu_per_min: float = 0.0,
             basal_u_per_h: float = 0.8,
             max_rate_u_per_h: float = 15.0,
             glucose_weight: float = 1.0,
             insulin_weight: float = 100.0,
             terminal_cost: Optional[np.ndarray] = None,
             terminal_state: Optional[np.ndarray] = None) -> BoxQP:
    """Assemble the quadratic programme for the current state.

    ``insulin_weight`` defaults to 100, the value part 3 derived from the
    requirement that the linear law stay valid to roughly 40 mg/dL below
    target; here the constraint is explicit, so the weight is a genuine
    preference rather than a validity condition, but keeping the same default
    makes the two controllers comparable.
    """
    horizon = matrices.horizon
    basal_mu = float(basal_u_per_h) * UNITS_PER_HOUR_TO_MU_PER_MIN
    max_mu = float(max_rate_u_per_h) * UNITS_PER_HOUR_TO_MU_PER_MIN
    if max_mu <= basal_mu:
        raise ValueError("max_rate_u_per_h must exceed basal_u_per_h")

    # Steady-state input that holds the setpoint against the estimated
    # disturbance; identical to synthesis.steady_state_target.
    target_input = (float(setpoint_deviation_mgdl) / matrices.dc_gain
                    - float(disturbance_mu_per_min))

    scale = UNITS_PER_HOUR_TO_MU_PER_MIN
    output_weight = float(glucose_weight)
    input_weight = float(insulin_weight) / (scale ** 2)

    gamma = matrices.forced_response
    reference = np.full(horizon, float(setpoint_deviation_mgdl), dtype=float)
    offset = (_mm(matrices.free_response, state)
              + _mm(gamma, np.full(horizon, float(disturbance_mu_per_min)))
              - reference)

    gram = _mm(gamma.T, gamma) * output_weight
    hessian = 2.0 * (gram + input_weight * np.eye(horizon))
    linear = (2.0 * output_weight * _mm(gamma.T, offset)
              - 2.0 * input_weight * np.full(horizon, target_input))

    if terminal_cost is not None:
        # Penalise the terminal state with the infinite-horizon Riccati matrix
        # from part 3. Where the constraints are inactive at the tail this
        # makes the finite-horizon problem equal to the infinite-horizon one,
        # so the horizon no longer has to cover the slowest pole.
        gamma_x = matrices.terminal_forced
        free_terminal = (_mm(matrices.terminal_free, state)
                         + _mm(gamma_x, np.full(horizon, float(disturbance_mu_per_min))))
        if terminal_state is not None:
            free_terminal = free_terminal - np.asarray(terminal_state, dtype=float)
        weighted = _mm(terminal_cost, gamma_x)          # (order, horizon)
        hessian = hessian + 2.0 * _mm(gamma_x.T, weighted)
        linear = linear + 2.0 * _mm(gamma_x.T, _mm(terminal_cost, free_terminal))

    lower = np.full(horizon, -basal_mu, dtype=float)
    upper = np.full(horizon, max_mu - basal_mu, dtype=float)
    return BoxQP(hessian=hessian, linear=linear, lower=lower, upper=upper)


@dataclass(frozen=True)
class QPSolution:
    """The minimiser, with the evidence that it is one."""

    inputs: np.ndarray
    iterations: int
    kkt_residual: float
    objective: float
    at_lower_bound: int
    at_upper_bound: int

    @property
    def first_input_mu_per_min(self) -> float:
        return float(self.inputs[0])


def kkt_residual(problem: BoxQP, inputs: np.ndarray) -> float:
    """``max |u - Pi(u - grad)|``; zero exactly at the optimum."""
    gradient = problem.gradient(inputs)
    return float(np.max(np.abs(inputs - problem.project(inputs - gradient))))


def solve_box_qp(problem: BoxQP, *, tolerance: float = 1e-9,
                 max_iterations: int = 5000,
                 warm_start: Optional[np.ndarray] = None) -> QPSolution:
    """Cyclic coordinate descent with exact per-coordinate minimisation.

    Each sweep updates every coordinate in turn to the value that minimises the
    objective with the others held fixed, then clips it into the box - which is
    the exact coordinate minimiser because the box is separable. For a strictly
    convex quadratic this converges to the unique global minimum.
    """
    size = problem.linear.shape[0]
    diagonal = np.diag(problem.hessian).copy()
    if float(np.min(diagonal)) <= 0.0:
        raise ValueError("Hessian has a non-positive diagonal entry; the "
                         "problem is not strictly convex")

    inputs = problem.project(np.zeros(size) if warm_start is None
                             else np.asarray(warm_start, dtype=float).copy())
    gradient = problem.gradient(inputs)

    iterations = 0
    for sweep in range(1, max_iterations + 1):
        iterations = sweep
        largest_move = 0.0
        for index in range(size):
            candidate = inputs[index] - gradient[index] / diagonal[index]
            candidate = min(max(candidate, problem.lower[index]),
                            problem.upper[index])
            delta = candidate - inputs[index]
            if delta != 0.0:
                inputs[index] = candidate
                gradient = gradient + problem.hessian[:, index] * delta
                largest_move = max(largest_move, abs(delta))
        if largest_move <= tolerance:
            break

    return QPSolution(
        inputs=inputs,
        iterations=iterations,
        kkt_residual=kkt_residual(problem, inputs),
        objective=problem.objective(inputs),
        at_lower_bound=int(np.sum(inputs <= problem.lower + 1e-12)),
        at_upper_bound=int(np.sum(inputs >= problem.upper - 1e-12)),
    )
