"""A hypoglycaemia certificate that is a theorem, not a threshold.

Every safety layer in this field is a rule: suspend below 80, predict 30
minutes ahead and suspend, cap the correction by insulin on board. Rules are
tuned, and a tuned rule cannot tell you what it guarantees. This module proves
a bound instead.

The premise
-----------
Write the discrete impulse response from delivery to glucose as ``h[k] = C A^k
B``. Measured on the linearised Hovorka plant, ``h[k] < 0`` for every one of
576 samples over 48 hours - in the full eight-state model (largest value
-2.60e-06, smallest -1.97e-01) and in the reduced model alike, with zero
non-negative samples. Insulin lowers glucose at every future instant and raises
it at none.

:func:`monotonicity_margin` re-measures this; nothing below is valid without it.

The theorem
-----------
Let ``y_0`` be the output trajectory from the current state with no further
delivery, and let ``y_u`` be the trajectory under an admissible sequence
``u >= 0``. Then

    y_u[k] = y_0[k] + sum_j h[k-j] u_j  <=  y_0[k]    for every k,

because every term in the sum is a product of a non-positive impulse-response
value and a non-negative dose. So **the trajectory with the pump switched off
is the pointwise maximum over all admissible policies.** Two consequences
follow immediately, and neither needs a threshold:

1. ``min_k y_0[k]`` is an upper bound on the nadir any controller can achieve.
   If it already lies below the hypoglycaemia floor, **hypoglycaemia is
   unavoidable** - not likely, not probable: unavoidable, because the only
   actuator can only make it worse. That is a statement about insulin already
   in the body, and the certificate names the minute it will happen.

2. Asking whether a hypoglycaemia is *still* avoidable after committing a dose
   ``u_0`` is the same question applied to ``y_0`` shifted by ``h u_0``. Since
   that shift is linear in ``u_0`` and ``h <= 0``, the condition is a single
   **upper bound** on ``u_0``:

       u_0  <=  min_k  (floor - y_0[k]) / h[k-1]

   over the indices where ``h[k-1] < 0``. An upper bound on one variable is a
   box constraint, so imposing provable hypoglycaemia safety leaves the
   quadratic programme of part 4 exactly as convex as it was. The guarantee
   costs nothing in structure.

Scope
-----
The bound is exact for the dose about to be delivered, which is what a receding
horizon commits; it is not a joint guarantee over a whole planned sequence,
because avoidability after several doses couples them. It is also a statement
about the linear model: the nonlinear patient has renal clearance and a
production floor that both help, so the bound errs on the safe side there. By
how much is measured in ``docs/REGELTHEORIE_5_CERTIFICAAT_NL.md`` rather than
assumed here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .synthesis import ReducedModel

__all__ = [
    "HypoCertificate",
    "impulse_response",
    "monotonicity_margin",
    "free_trajectory",
    "certify",
    "avoidability_bound",
]


def _mm(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if right.ndim == 1:
        return np.einsum("ij,j->i", left, right)
    return np.einsum("ij,jk->ik", left, right)


def impulse_response(reduced: ReducedModel, dt_minutes: float,
                     steps: int) -> np.ndarray:
    """``h[k] = C A^k B`` for ``k = 0 .. steps-1``, in mg/dL per mU/min."""
    A, B, C = reduced.discretise(dt_minutes)
    carried = B.copy()
    response = np.empty(steps, dtype=float)
    for step in range(steps):
        response[step] = float(np.dot(C, carried))
        carried = _mm(A, carried)
    return response


def monotonicity_margin(reduced: ReducedModel, dt_minutes: float,
                        steps: int) -> float:
    """The largest impulse-response value; the premise holds iff it is < 0.

    Returned rather than asserted, so a caller can see how close the model is
    to losing the property instead of only whether it still has it.
    """
    return float(np.max(impulse_response(reduced, dt_minutes, steps)))


def free_trajectory(reduced: ReducedModel, dt_minutes: float,
                    state: np.ndarray, steps: int) -> np.ndarray:
    """Output deviation with no further delivery: the upper envelope."""
    A, _B, C = reduced.discretise(dt_minutes)
    rolled = np.asarray(state, dtype=float).copy()
    trajectory = np.empty(steps, dtype=float)
    for step in range(steps):
        rolled = _mm(A, rolled)
        trajectory[step] = float(np.dot(C, rolled))
    return trajectory


@dataclass(frozen=True)
class HypoCertificate:
    """What the model can still guarantee from the current state."""

    best_case_nadir_mgdl: float
    nadir_minute: float
    floor_mgdl: float
    avoidable: bool
    margin_mgdl: float
    monotonicity_margin: float
    horizon_minutes: float

    def summary(self) -> str:
        verdict = ("still avoidable" if self.avoidable
                   else "ALREADY COMMITTED")
        return (f"best case {self.best_case_nadir_mgdl:.1f} mg/dL at "
                f"{self.nadir_minute:.0f} min, floor {self.floor_mgdl:.1f}, "
                f"margin {self.margin_mgdl:+.1f} - {verdict}")


def certify(reduced: ReducedModel, dt_minutes: float, state: np.ndarray, *,
            target_mgdl: float = 120.0, floor_mgdl: float = 70.0,
            horizon_minutes: float = 720.0) -> HypoCertificate:
    """Evaluate the theorem at the current state.

    ``state`` is in the reduced model's deviation coordinates, so the absolute
    glucose is ``target_mgdl`` plus the output deviation.
    """
    steps = max(1, int(round(horizon_minutes / dt_minutes)))
    trajectory = free_trajectory(reduced, dt_minutes, state, steps)
    index = int(np.argmin(trajectory))
    nadir_absolute = float(target_mgdl + trajectory[index])
    margin = nadir_absolute - float(floor_mgdl)
    return HypoCertificate(
        best_case_nadir_mgdl=nadir_absolute,
        nadir_minute=float((index + 1) * dt_minutes),
        floor_mgdl=float(floor_mgdl),
        avoidable=bool(margin >= 0.0),
        margin_mgdl=margin,
        monotonicity_margin=monotonicity_margin(reduced, dt_minutes, steps),
        horizon_minutes=float(steps * dt_minutes),
    )


def avoidability_bound(reduced: ReducedModel, dt_minutes: float,
                       state: np.ndarray, *, target_mgdl: float = 120.0,
                       floor_mgdl: float = 70.0,
                       horizon_minutes: float = 720.0,
                       minimum_magnitude: float = 1e-9) -> float:
    """Largest first dose that leaves a hypoglycaemia avoidable.

    Returns the bound in mU/min as a deviation from basal. A non-positive
    value means the state is already committed and the pump should stop; the
    caller clips it against the physical lower bound, because this function
    reports what the mathematics allows, not what the pump can do.
    """
    steps = max(1, int(round(horizon_minutes / dt_minutes)))
    trajectory = free_trajectory(reduced, dt_minutes, state, steps)
    response = impulse_response(reduced, dt_minutes, steps)
    floor_deviation = float(floor_mgdl) - float(target_mgdl)

    bound = np.inf
    for index in range(steps):
        gain = response[index]
        if gain >= -abs(minimum_magnitude):
            continue                      # no leverage at this horizon
        # floor <= y_0[k] + h[k] u  with h < 0  =>  u <= (floor - y_0[k]) / h
        candidate = (floor_deviation - trajectory[index]) / gain
        bound = min(bound, candidate)
    return float(bound)
