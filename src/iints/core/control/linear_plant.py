"""The insulin-to-glucose plant, linearised around a basal operating point.

Every controller in this SDK so far was tuned: the PID by its gains, the MPC by
handing a nonlinear simulation to a numerical optimiser. Neither produces a
statement you can check. This module is the foundation for controllers whose
properties are *derived*: it turns a configured patient into the linear
state-space model that control theory can reason about.

Research and education only; not a medical device.

The derivation
--------------
Take the control-relevant part of the Hovorka subsystem - no meal, no
exercise, no stress, no glucagon, no graft - and write the state as

    x = [Q1, Q2, S1, S2, I, x1, x2, x3]

with Q1, Q2 the accessible and non-accessible glucose masses (mg), S1, S2 the
subcutaneous insulin depots (mU), I plasma insulin (mU/L) and x1, x2, x3 the
three insulin actions. The input u is the insulin delivery rate in mU/min and
the output y is plasma glucose in mg/dL::

    dQ1/dt = -F_01c(Q1) - F_R(Q1) - x1*Q1 + k12*Q2 + EGP_0*(1 - x3)
    dQ2/dt = x1*Q1 - (k12 + x2)*Q2
    dS1/dt = u - S1/t_max_I
    dS2/dt = (S1 - S2)/t_max_I
    dI/dt  = S2/(t_max_I*V_I) - k_e*I
    dxi/dt = -k_ai*xi + k_bi*I                     i = 1, 2, 3
    y      = Q1 / V_G                              V_G in dL

Only two terms are nonlinear: the bilinear products ``x1*Q1`` and ``x2*Q2``,
plus the two glucose-dependent fluxes. Linearising about a steady state
(Q1@, Q2@, S1@, S2@, I@, x1@, x2@, x3@) is therefore exact in every other
entry, and the Jacobian is written out by hand below rather than estimated.

Two consequences worth noting, because they are what make the result
checkable:

* **The insulin path is a chain of first-order lags** - two depots, the plasma
  pool and the action compartment - so the transfer function from u to y has
  relative degree five and no finite zeros from that path. A controller cannot
  act faster than that chain allows, and the chain is set by t_max_I, k_e and
  k_a1, all of which are published numbers.
* **The DC gain is the basal dose response.** A sustained change of du in the
  delivery rate moves the steady-state glucose by ``-C A^-1 B * du``. That is
  the same quantity ``measure_basal_dose_response`` measures on the nonlinear
  model, so the linearisation can be falsified against it.

Domain
------
The derivation assumes the operating point lies where insulin-independent
uptake is saturated, i.e. glucose at or above 81 mg/dL, because ``F_01c`` has a
kink there. Below it the model switches branch and the linearisation would be
about a non-differentiable point, so :func:`linearise` refuses rather than
returning a quietly wrong matrix. The renal term is smooth everywhere and is
differentiated, not neglected.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

__all__ = ["LinearPlant", "linearise", "STATE_NAMES"]

STATE_NAMES: Tuple[str, ...] = ("Q1", "Q2", "S1", "S2", "I", "x1", "x2", "x3")

_LOW_GLUCOSE_KNEE_MGDL = 81.0
_RENAL_THRESHOLD_MGDL = 162.0
_RENAL_SPLAY_MGDL = 10.0
_RENAL_RATE_PER_MIN = 0.003


@dataclass(frozen=True)
class LinearPlant:
    """A continuous-time linearisation ``dx/dt = A x + B u``, ``y = C x``.

    State, input and output are deviations from the operating point. The input
    is in mU/min and the output in mg/dL, which is why
    :meth:`dc_gain_per_u_per_h` exists: pumps are programmed in U/h.
    """

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    operating_point: Dict[str, float]
    parameters: Dict[str, float] = field(default_factory=dict)

    @property
    def order(self) -> int:
        return int(self.A.shape[0])

    def poles(self) -> np.ndarray:
        """Eigenvalues of A, slowest (least negative real part) first."""
        values = np.linalg.eigvals(self.A)
        return values[np.argsort(-values.real)]

    def time_constants_minutes(self) -> np.ndarray:
        """-1/Re(pole) for each pole, longest first."""
        real = self.poles().real
        with np.errstate(divide="ignore"):
            return np.sort(-1.0 / real)[::-1]

    def is_stable(self, margin: float = 0.0) -> bool:
        return bool(np.all(self.poles().real < -margin))

    def dc_gain(self) -> float:
        """Steady-state mg/dL per sustained mU/min of extra insulin.

        Negative: more insulin lowers glucose. Defined only for a stable A.

        Solved in closed form rather than by inverting A, because the structure
        makes it unnecessary. For a constant input the insulin chain settles at

            S1 = S2 = u * t_max_I,   I = u / (V_I * k_e),   xi = (k_bi/k_ai) * I

        and the two glucose states then satisfy a 2x2 system whose inverse is
        written out. The chain is read back out of A itself, so the two stay
        consistent by construction.
        """
        if not self.is_stable():
            raise ValueError("DC gain is undefined for an unstable plant")
        A = self.A
        # Insulin chain at steady state, per unit of sustained input (mU/min).
        # Each stage is first order, so each contributes one static gain.
        depot_1 = 1.0 / (-A[2, 2])                       # S1 = u * t_max_I
        depot_2 = (A[3, 2] / (-A[3, 3])) * depot_1       # S2 = S1
        insulin = (A[4, 3] / (-A[4, 4])) * depot_2       # I  = S2 / (t_max_I*V_I*k_e)
        actions = [(A[row, 4] / (-A[row, row])) * insulin for row in (5, 6, 7)]
        # glucose pair: [[A00, A01], [A10, A11]] q = -[forcing]
        forcing = np.array([
            A[0, 5] * actions[0] + A[0, 7] * actions[2],
            A[1, 5] * actions[0] + A[1, 6] * actions[1],
        ])
        determinant = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
        if abs(determinant) < 1e-18:
            raise ValueError("glucose subsystem is singular at this operating point")
        delta_q1 = (-forcing[0] * A[1, 1] + forcing[1] * A[0, 1]) / determinant
        return float(self.C[0] * delta_q1)

    def dc_gain_per_u_per_h(self) -> float:
        """Steady-state mg/dL per sustained U/h, the unit a pump is set in."""
        return self.dc_gain() * 1000.0 / 60.0

    def discretise(self, dt_minutes: float) -> Tuple[np.ndarray, np.ndarray]:
        """Exact zero-order-hold discretisation over one pump step.

        Uses the block identity

            expm([[A, B], [0, 0]] * dt) = [[Ad, Bd], [0, 1]]

        so the integral of the matrix exponential is never approximated.
        """
        if not math.isfinite(dt_minutes) or dt_minutes <= 0.0:
            raise ValueError("dt_minutes must be finite and positive")
        order = self.order
        block = np.zeros((order + 1, order + 1), dtype=float)
        block[:order, :order] = self.A
        block[:order, order] = self.B
        exponential = _matrix_exponential(block * float(dt_minutes))
        return exponential[:order, :order].copy(), exponential[:order, order].copy()

    def summary(self) -> Dict[str, Any]:
        """The numbers a reader needs to judge the plant, in one dict."""
        return {
            "order": self.order,
            "stable": self.is_stable(),
            "poles_per_min": [complex(value) for value in self.poles()],
            "time_constants_min": [float(value)
                                   for value in self.time_constants_minutes()],
            "dc_gain_mgdl_per_mU_per_min": self.dc_gain(),
            "dc_gain_mgdl_per_U_per_h": self.dc_gain_per_u_per_h(),
            "operating_point": dict(self.operating_point),
        }


def _matrix_exponential(matrix: np.ndarray, terms: int = 18) -> np.ndarray:
    """exp(M) by scaling and squaring with a Taylor series.

    Only matrix multiplication is used - no factorisation, no solve - so the
    result does not depend on a LAPACK path being available. Scaling brings the
    norm below 1/2, where an 18-term Taylor series is accurate to well beyond
    double precision, and the squaring undoes the scaling exactly.
    """
    norm = float(np.max(np.sum(np.abs(matrix), axis=1)))
    squarings = max(0, int(np.ceil(np.log2(max(norm, 1e-300) / 0.5)))) if norm > 0.5 else 0
    scaled = matrix / float(2 ** squarings)
    result = np.eye(matrix.shape[0], dtype=float)
    term = np.eye(matrix.shape[0], dtype=float)
    for index in range(1, terms + 1):
        term = np.einsum("ij,jk->ik", term, scaled) / float(index)
        result = result + term
    for _ in range(squarings):
        result = np.einsum("ij,jk->ik", result, result)
    return result


def _renal_derivative_per_min(glucose_mgdl: float) -> float:
    """d(F_R)/dQ1 in 1/min.

    ``F_R = 0.003 * V_G * softplus(G - 162)`` with the softplus in mg/dL, so
    with ``G = Q1 / V_G`` the volume cancels and only the logistic remains.
    """
    exponent = (float(glucose_mgdl) - _RENAL_THRESHOLD_MGDL) / _RENAL_SPLAY_MGDL
    logistic = 1.0 / (1.0 + math.exp(-exponent)) if exponent > -700.0 else 0.0
    return _RENAL_RATE_PER_MIN * logistic


def linearise(patient: Any, *, state: Optional[np.ndarray] = None) -> LinearPlant:
    """Linearise a configured ``HovorkaPatientModel`` about its own state.

    Pass ``state`` to linearise about a specific ODE state vector; by default
    the patient's current state is used, which after construction is its basal
    steady state.
    """
    params = patient.params
    ode_state = np.asarray(patient.get_state()["ode_state"] if state is None
                           else state, dtype=float)
    volume_dl = float(patient._glucose_volume_dl())

    Q1, Q2 = float(ode_state[0]), float(ode_state[1])
    insulin = float(ode_state[4])
    x1, x2, x3 = float(ode_state[5]), float(ode_state[6]), float(ode_state[7])
    glucose = Q1 / volume_dl

    if glucose < _LOW_GLUCOSE_KNEE_MGDL:
        raise ValueError(
            f"operating point at {glucose:.1f} mg/dL is below the "
            f"{_LOW_GLUCOSE_KNEE_MGDL:.0f} mg/dL kink in insulin-independent "
            "uptake; the model is not differentiable there, so no "
            "linearisation is returned")

    weight = float(params.body_weight_kg)
    t_max_I = float(patient._insulin_tmax_minutes())
    volume_insulin = float(params.V_I_per_kg) * weight
    egp_0 = float(params.EGP_0_per_kg) * weight
    uptake_0 = float(params.F_01c_per_kg) * weight

    sensitivity = (float(patient._basal_parameter_scale)
                   * float(patient._clinical_sensitivity_scale)
                   * float(patient.molecular_affinity_scalar))
    k_b1 = float(params.S_IT) * float(params.k_a1) * sensitivity
    k_b2 = (float(params.S_ID) * float(params.k_a2) * sensitivity
            * float(patient.muscle_sensitivity_scalar))
    k_b3 = (float(params.S_IE) * float(params.k_a3) * sensitivity
            * float(patient.liver_sensitivity_scalar))

    # Above the 81 mg/dL kink F_01c is constant, so only the renal term carries
    # a glucose dependence into the Q1 row.
    renal_derivative = _renal_derivative_per_min(glucose)

    A = np.zeros((8, 8), dtype=float)
    A[0, 0] = -renal_derivative - x1
    A[0, 1] = float(params.k_12)
    A[0, 5] = -Q1
    A[0, 7] = -egp_0
    A[1, 0] = x1
    A[1, 1] = -(float(params.k_12) + x2)
    A[1, 5] = Q1
    A[1, 6] = -Q2
    A[2, 2] = -1.0 / t_max_I
    A[3, 2] = 1.0 / t_max_I
    A[3, 3] = -1.0 / t_max_I
    A[4, 3] = 1.0 / (t_max_I * volume_insulin)
    A[4, 4] = -float(params.k_e)
    A[5, 4], A[5, 5] = k_b1, -float(params.k_a1)
    A[6, 4], A[6, 6] = k_b2, -float(params.k_a2)
    A[7, 4], A[7, 7] = k_b3, -float(params.k_a3)

    B = np.zeros(8, dtype=float)
    B[2] = 1.0                      # mU/min enters the first depot

    C = np.zeros(8, dtype=float)
    C[0] = 1.0 / volume_dl          # mg -> mg/dL

    return LinearPlant(
        A=A, B=B, C=C,
        operating_point={
            "glucose_mgdl": glucose,
            "basal_rate_u_per_h": float(patient.basal_insulin_rate),
            "plasma_insulin_mu_per_l": insulin,
            "Q1_mg": Q1, "Q2_mg": Q2,
            "x1_per_min": x1, "x2_per_min": x2, "x3": x3,
        },
        parameters={
            "t_max_I_min": t_max_I, "k_e_per_min": float(params.k_e),
            "k_a1_per_min": float(params.k_a1), "k_12_per_min": float(params.k_12),
            "V_G_dl": volume_dl, "V_I_l": volume_insulin,
            "EGP_0_mg_per_min": egp_0, "F_01_mg_per_min": uptake_0,
            "renal_derivative_per_min": renal_derivative,
        },
    )
