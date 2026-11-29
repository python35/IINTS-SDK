"""Optimal feedback for the insulin plant, solved without a linear solver.

Research and education only; not a medical device.

The idea
--------
Deel 2 established that the eight-state model is formally observable from
glucose but practically not: after balancing, the observability condition
number is still 7.7e9, driven by a 107:1 spread of time constants. So the
controller is designed on a **reduced** model, and the reduction is derived
rather than guessed.

Reduction by pole residualisation
---------------------------------
Keep the slowest poles and residualise the rest by setting ``s = 0`` in their
factors. That preserves ``G(0)`` exactly - the steady-state behaviour, which is
the part a basal-rate controller lives on - and discards only the fast detail
that a five-minute sample cannot see anyway. With three poles kept::

    G_r(s) = K / [ (1 + s*tau_1)(1 + s*tau_2)(1 + s*tau_3) ],   K = G(0)

Offset-free tracking, and where the disturbance may live
-------------------------------------------------------
A controller built on a nominal model carries a steady-state error whenever the
real patient differs from it - which is always. The remedy is an integrating
disturbance ``d`` entering where the input does::

    [x; d]_{k+1} = [[Ad, Bd], [0, 1]] [x; d]_k + [Bd; 0] u_k
    y_k          = [Cd, 0] [x; d]_k

but it belongs in the **estimator**, not in the regulator cost, and the reason
is mathematical rather than stylistic. The disturbance row of the input matrix
is zero - a disturbance is something to be explained, not something the pump may
push - so that mode is uncontrollable, and it sits at ``z = 1``, which is
marginally stable. A discrete Riccati equation has a stabilising solution only
when its uncontrollable modes are asymptotically stable, so augmenting the LQR
model makes the recursion diverge. It does: 200000 iterations without
convergence.

The correct architecture separates the two jobs:

* the **regulator** is designed on the nominal reduced model and returns ``K``;
* the **estimator** runs on the augmented model and returns ``L``, so the
  estimate of ``d`` absorbs whatever constant offset the real patient shows;
* a **target calculation** turns the setpoint and the current ``d_hat`` into the
  pair ``(x_s, u_s)`` that holds that setpoint, and the law applied is
  ``u = u_s - K (x_hat - x_s)``.

The steady-state error is then exactly zero for any constant disturbance, by
construction rather than by tuning.

Why no matrix inverse appears
-----------------------------
The plant has one input and one output. In the Riccati recursion

    P <- A' P A - A' P B (R + B' P B)^-1 B' P A + Q

the bracket ``R + B' P B`` is a 1x1 matrix, i.e. a number, so the inverse is a
division. The dual recursion for the estimator is a division for the same
reason. The whole synthesis therefore needs only matrix products and scalar
arithmetic - which is also what makes it runnable where the BLAS entry point
for ``numpy.linalg.solve`` is unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

__all__ = [
    "ReducedModel",
    "LQRDesign",
    "reduce_to_slowest_poles",
    "reduce_with_zeros",
    "solve_dare",
    "design_lqr",
    "design_estimator",
    "steady_state_target",
    "closed_loop_response",
]


def _mm(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Matrix product via einsum.

    Mathematically identical to ``@``; einsum does not depend on the BLAS
    entry point that this project's sandbox cannot load.
    """
    if left.ndim == 2 and right.ndim == 2:
        return np.einsum("ij,jk->ik", left, right)
    if left.ndim == 2 and right.ndim == 1:
        return np.einsum("ij,j->i", left, right)
    if left.ndim == 1 and right.ndim == 2:
        return np.einsum("i,ik->k", left, right)
    return np.einsum("i,i->", left, right)


@dataclass(frozen=True)
class ReducedModel:
    """A low-order continuous model that matches ``G(0)`` of the full plant."""

    time_constants_minutes: np.ndarray
    dc_gain: float
    discarded_minutes: np.ndarray
    numerator: Optional[np.ndarray] = None     # ascending powers of s
    denominator: Optional[np.ndarray] = None   # ascending powers of s, monic
    discarded_zero_minutes: Optional[np.ndarray] = None

    @property
    def order(self) -> int:
        return int(len(self.time_constants_minutes))

    @property
    def carries_zeros(self) -> bool:
        """Whether this reduction reproduces transient shape, not only gain."""
        return self.numerator is not None and len(self.numerator) > 1

    def _companion_realisation(self):
        """Controllable companion form, the only realisation carrying zeros."""
        denominator = np.asarray(self.denominator, dtype=float)
        numerator = np.asarray(self.numerator, dtype=float)
        order = len(denominator) - 1
        A = np.zeros((order, order), dtype=float)
        for index in range(order - 1):
            A[index, index + 1] = 1.0
        A[order - 1, :] = -denominator[:order] / denominator[order]
        B = np.zeros(order, dtype=float)
        B[order - 1] = 1.0 / denominator[order]
        C = np.zeros(order, dtype=float)
        C[:len(numerator)] = numerator
        return A, B, C

    def state_space(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """State-space realisation of the reduced model.

        With an explicit numerator the realisation is the controllable
        companion form, which is the only way to carry zeros; without one it is
        a cascade of first-order lags, which keeps every state physically
        readable - each one is the output of one lag - but has no zeros at all
        and therefore gets transient shape wrong even when the poles and the
        DC gain are right. See :func:`reduce_with_zeros`.
        """
        if self.numerator is not None:
            return self._companion_realisation()
        order = self.order
        A = np.zeros((order, order), dtype=float)
        B = np.zeros(order, dtype=float)
        C = np.zeros(order, dtype=float)
        taus = np.asarray(self.time_constants_minutes, dtype=float)
        for index, tau in enumerate(taus):
            A[index, index] = -1.0 / tau
            if index == 0:
                B[index] = 1.0 / tau
            else:
                A[index, index - 1] = 1.0 / tau
        C[order - 1] = self.dc_gain
        return A, B, C

    def discretise(self, dt_minutes: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        from iints.core.control.linear_plant import _matrix_exponential

        A, B, C = self.state_space()
        order = self.order
        block = np.zeros((order + 1, order + 1), dtype=float)
        block[:order, :order] = A
        block[:order, order] = B
        exponential = _matrix_exponential(block * float(dt_minutes))
        return (exponential[:order, :order].copy(),
                exponential[:order, order].copy(), C.copy())


def reduce_to_slowest_poles(plant, keep: int = 3) -> ReducedModel:
    """Keep the ``keep`` slowest time constants, residualise the rest.

    The DC gain is taken from the full plant, so ``G_r(0) = G(0)`` exactly.
    """
    if keep < 1:
        raise ValueError("keep must be at least 1")
    constants = np.asarray(plant.time_constants_minutes(), dtype=float)
    constants = np.sort(constants)[::-1]
    if keep > len(constants):
        raise ValueError(f"plant has only {len(constants)} modes")
    return ReducedModel(
        time_constants_minutes=constants[:keep].copy(),
        dc_gain=float(plant.dc_gain()),
        discarded_minutes=constants[keep:].copy(),
    )


def solve_dare(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: float,
               *, tolerance: float = 1e-12, max_iterations: int = 200000
               ) -> Tuple[np.ndarray, int]:
    """Discrete algebraic Riccati equation for a single input.

    Iterates ``P <- A'PA - A'PB (R + B'PB)^-1 B'PA + Q`` from ``P = Q``. For a
    stabilisable, detectable pair this converges monotonically to the unique
    positive-semidefinite solution. With one input the bracket is scalar, so no
    inverse is formed.

    Returns the solution and the number of iterations used.
    """
    if R <= 0.0:
        raise ValueError("R must be positive for the bracket to be invertible")
    P = np.array(Q, dtype=float, copy=True)
    for iteration in range(1, max_iterations + 1):
        PA = _mm(P, A)
        PB = _mm(P, B)
        bracket = float(R + np.dot(B, PB))
        updated = _mm(A.T, PA) - np.outer(_mm(A.T, PB), _mm(PB, A)) / bracket + Q
        change = float(np.max(np.abs(updated - P)))
        P = updated
        if change < tolerance * max(1.0, float(np.max(np.abs(P)))):
            return P, iteration
    raise RuntimeError(f"Riccati recursion did not converge in {max_iterations} iterations")


@dataclass(frozen=True)
class LQRDesign:
    """A finished design: gains, closed-loop poles and the model behind them."""

    gain: np.ndarray
    riccati: np.ndarray
    closed_loop: np.ndarray
    estimator_gain: Optional[np.ndarray]
    iterations: int
    weights: Dict[str, float]

    def closed_loop_poles(self) -> np.ndarray:
        values = np.linalg.eigvals(self.closed_loop)
        return values[np.argsort(-np.abs(values))]

    def spectral_radius(self) -> float:
        return float(np.max(np.abs(self.closed_loop_poles())))

    def is_stable(self) -> bool:
        return self.spectral_radius() < 1.0

    def dominant_time_constant_minutes(self, dt_minutes: float) -> float:
        """From the slowest closed-loop pole: tau = -dt / ln|z|."""
        radius = self.spectral_radius()
        if radius <= 0.0:
            return 0.0
        if radius >= 1.0:
            return float("inf")
        return float(-dt_minutes / np.log(radius))


def design_lqr(reduced: ReducedModel, dt_minutes: float, *,
               glucose_weight: float = 1.0,
               insulin_weight: float = 1.0) -> LQRDesign:
    """Optimal feedback on the reduced model, in physical units.

    ``glucose_weight`` prices one mg/dL of deviation and ``insulin_weight`` one
    U/h of deviation from basal, so their ratio has a reading: how many mg/dL
    of sustained error is worth one U/h of extra insulin.
    """
    Ad, Bd, Cd = reduced.discretise(dt_minutes)

    # Output weighting: penalise glucose, not the internal coordinates.
    scale_u = 1000.0 / 60.0                       # U/h -> mU/min
    Q = glucose_weight * np.outer(Cd, Cd)
    R = float(insulin_weight) / (scale_u ** 2)

    riccati, iterations = solve_dare(Ad, Bd, Q, R)
    bracket = float(R + np.dot(Bd, _mm(riccati, Bd)))
    gain = _mm(_mm(Bd, riccati), Ad) / bracket
    closed_loop = Ad - np.outer(Bd, gain)

    return LQRDesign(
        gain=gain, riccati=riccati, closed_loop=closed_loop,
        estimator_gain=None, iterations=iterations,
        weights={"glucose_weight": float(glucose_weight),
                 "insulin_weight": float(insulin_weight),
                 "R_per_mU_per_min_squared": R,
                 "dt_minutes": float(dt_minutes)},
    )


def design_estimator(reduced: ReducedModel, dt_minutes: float, *,
                     process_noise: float = 1.0, measurement_noise: float = 100.0,
                     integrating_disturbance: bool = True) -> np.ndarray:
    """Steady-state estimator gain from the dual Riccati recursion.

    ``measurement_noise`` is the CGM variance in (mg/dL)^2; 100 corresponds to a
    standard deviation of 10 mg/dL, which is the order a real sensor delivers.
    The dual problem has one output, so again only a division is needed.
    """
    Ad, Bd, Cd = reduced.discretise(dt_minutes)
    order = reduced.order
    if integrating_disturbance:
        A = np.zeros((order + 1, order + 1), dtype=float)
        A[:order, :order] = Ad
        A[:order, order] = Bd
        A[order, order] = 1.0
        C = np.zeros(order + 1, dtype=float)
        C[:order] = Cd
        W = np.eye(order + 1) * float(process_noise)
    else:
        A, C, W = Ad, Cd, np.eye(order) * float(process_noise)

    # Dual: swap (A, B) for (A', C') and solve the same recursion.
    covariance, _ = solve_dare(A.T, C, W, float(measurement_noise))
    bracket = float(measurement_noise + np.dot(C, _mm(covariance, C)))
    return _mm(covariance, C) / bracket


def steady_state_target(reduced: ReducedModel, dt_minutes: float,
                        setpoint_deviation_mgdl: float,
                        disturbance_mu_per_min: float) -> Tuple[np.ndarray, float]:
    """The (x_s, u_s) that holds a setpoint despite an estimated disturbance.

    At steady state ``x_s = Ad x_s + Bd (u_s + d)`` and ``Cd x_s = r``. For the
    cascade the solution is available in closed form: the DC gain from total
    input to output is ``reduced.dc_gain`` (mg/dL per mU/min), so the total
    input needed is ``r / dc_gain`` and the controller must supply whatever the
    disturbance does not::

        u_s = r / dc_gain - d

    and ``x_s`` is the state the cascade settles in under that total input,
    which for a chain of lags is the same value in every stage, scaled.
    """
    Ad, Bd, Cd = reduced.discretise(dt_minutes)
    total_input = float(setpoint_deviation_mgdl) / float(reduced.dc_gain)
    control_input = total_input - float(disturbance_mu_per_min)
    # Each lag settles at the same steady value; propagate it through the chain
    # so the vector is consistent with Ad, Bd rather than assumed.
    state: np.ndarray = np.zeros(reduced.order, dtype=float)
    for _ in range(4000):
        updated = _mm(Ad, state) + Bd * total_input
        if float(np.max(np.abs(updated - state))) < 1e-14 * max(
                1.0, float(np.max(np.abs(updated)))):
            state = updated
            break
        state = updated
    return state, control_input


def closed_loop_response(reduced: ReducedModel, design: "LQRDesign",
                         dt_minutes: float, steps: int,
                         initial_deviation_mgdl: float) -> np.ndarray:
    """Glucose deviation over time under ``u = -K x``, state known exactly.

    This is the nominal response the design promises; the controller against
    the real nonlinear patient is checked separately.
    """
    Ad, Bd, Cd = reduced.discretise(dt_minutes)
    # Start from the minimum-norm state whose output is the requested
    # deviation. Indexing one coordinate only would assume the cascade
    # realisation; in companion coordinates C holds numerator coefficients and
    # its last entry can be zero.
    state = Cd * (float(initial_deviation_mgdl) / float(np.dot(Cd, Cd)))
    trace = np.empty(steps, dtype=float)
    for index in range(steps):
        control = -float(np.dot(design.gain, state))
        state = _mm(Ad, state) + Bd * control
        trace[index] = float(np.dot(Cd, state))
    return trace


def reduce_with_zeros(plant, keep_poles: int = 3,
                      keep_zeros: Optional[int] = None) -> ReducedModel:
    """Reduce by keeping the slowest poles **and** the slowest zeros.

    Why this exists
    ---------------
    :func:`reduce_to_slowest_poles` matches the poles and ``G(0)`` exactly and
    was checked on both - which turned out not to be enough. A cascade of lags
    has no zeros, while this plant has three real ones, so the transient shape
    is wrong even at full order: retaining all eight poles still understates
    the nadir of a one-unit bolus by 7.9 mg/dL (-31.5 against -39.5 mg/dL) and
    puts it 265 minutes too late. A reduction that does not converge to the
    original at full order is not a reduction.

    Keeping the zeros fixes that, at the cost of the readable cascade: a
    transfer function with zeros cannot be realised as a chain of lags, so the
    states become companion coordinates with no individual meaning. That is the
    honest trade, and it is why both reductions are kept rather than one being
    deleted - the cascade is still the right picture for explaining the plant,
    and this one is the right model for predicting it.

    Parameters
    ----------
    keep_poles
        How many of the slowest poles to retain.
    keep_zeros
        How many of the slowest zeros to retain; ``None`` keeps every zero that
        is slower than the fastest retained pole, which is the choice that
        keeps relative degree meaningful.
    """
    from iints.core.control.transfer_function import transfer_function

    function = transfer_function(plant)
    poles = np.asarray(function.poles(), dtype=complex)
    zeros = np.asarray(function.zeros(), dtype=complex)

    order = int(np.argsort(np.abs(np.real(poles)))[:keep_poles].size)
    kept_poles = poles[np.argsort(np.abs(np.real(poles)))][:keep_poles]
    dropped_poles = poles[np.argsort(np.abs(np.real(poles)))][keep_poles:]

    sorted_zeros = zeros[np.argsort(np.abs(np.real(zeros)))] if zeros.size else zeros
    if keep_zeros is None and sorted_zeros.size:
        fastest_kept_pole = float(np.max(np.abs(np.real(kept_poles))))
        mask = np.abs(np.real(sorted_zeros)) <= fastest_kept_pole
        kept_zeros = sorted_zeros[mask]
        dropped_zeros = sorted_zeros[~mask]
    elif sorted_zeros.size:
        kept_zeros = sorted_zeros[:keep_zeros]
        dropped_zeros = sorted_zeros[keep_zeros:]
    else:
        kept_zeros = sorted_zeros
        dropped_zeros = sorted_zeros

    # Monic denominator and numerator from the retained roots.
    denominator = np.array([1.0 + 0.0j])
    for pole in kept_poles:
        denominator = np.convolve(denominator, np.array([-pole, 1.0 + 0.0j]))
    numerator = np.array([1.0 + 0.0j])
    for zero in kept_zeros:
        numerator = np.convolve(numerator, np.array([-zero, 1.0 + 0.0j]))

    # Scale so the reduced model reproduces G(0) exactly, as before.
    dc_gain = float(plant.dc_gain())
    scale = dc_gain * denominator[0] / numerator[0]
    numerator = numerator * scale

    for name, array in (("denominator", denominator), ("numerator", numerator)):
        imaginary = float(np.max(np.abs(np.imag(array))))
        reference = max(1.0, float(np.max(np.abs(np.real(array)))))
        if imaginary > 1e-8 * reference:
            raise ValueError(
                f"retained {name} roots are not closed under conjugation; "
                f"largest imaginary coefficient {imaginary:.3e}")

    def _minutes(roots):
        values = [-1.0 / float(np.real(root)) for root in roots
                  if abs(float(np.real(root))) > 0.0]
        return np.array(sorted(values, reverse=True), dtype=float)

    return ReducedModel(
        time_constants_minutes=_minutes(kept_poles),
        dc_gain=dc_gain,
        discarded_minutes=_minutes(dropped_poles),
        numerator=np.real(numerator).copy(),
        denominator=np.real(denominator).copy(),
        discarded_zero_minutes=_minutes(dropped_zeros),
    )
