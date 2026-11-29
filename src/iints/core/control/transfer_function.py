"""The insulin-to-glucose transfer function, in closed form.

Research and education only; not a medical device.

Why not just invert the state space
-----------------------------------
The eight-state linearisation is *formally* observable and controllable from
glucose alone - every singular value of the observability matrix is non-zero -
but after balancing the state magnitudes its condition number is still
7.7e9, and the controllability matrix is worse. That is not a units artefact:
it survives a diagonal similarity transform, which leaves the poles unchanged.
It is the time-constant spread. The slowest mode is 768 min and the fastest
7.2 min, a ratio of 107, and the observability matrix contains ``C A^7``, which
amplifies that ratio to about 1e14.

The practical consequence: you cannot reconstruct eight states from one noisy
CGM signal, and a controller that pretends otherwise is lying. The way out is
not better numerics but a smaller model - and the structure hands one over,
because the plant is a **cascade**.

The factorisation
-----------------
Insulin enters a chain of first-order lags and only then reaches glucose::

    u --> S1 --> S2 --> I --> x1, x2, x3 --> (Q1, Q2) --> y

Each stage is first order, so each contributes exactly one factor::

    S1/u  = 1 / (s + 1/t)                      t = t_max_I
    S2/S1 = (1/t) / (s + 1/t)
    I/S2  = 1 / (t * V_I * (s + k_e))
    xi/I  = k_bi / (s + k_ai)                  i = 1, 2, 3

so that

    xi(s)/u(s) = k_bi / [ t * V_I * (s + 1/t)^2 * (s + k_e) * (s + k_ai) ]

The glucose pair is the only block that is not a scalar lag. With

    M = [[a, b], [c, d]]   a = A[0,0], b = k12, c = x1°, d = -(k12 + x2°)

the two masses satisfy ``(sI - M) q = f`` with forcing

    f1 = -Q1° * x1 - EGP_0 * x3
    f2 =  Q1° * x1 - Q2° * x2

and Cramer's rule gives

    Q1(s) = [ (s - d) f1 + b f2 ] / [ (s - a)(s - d) - b c ]

Dividing by V_G yields y(s)/u(s) as a ratio of polynomials with **no matrix
inverse anywhere**. Every pole is either a named rate constant or a root of the
2x2 glucose determinant, and the numerator is where the three insulin actions
interfere - which is what makes the plant more than a chain of lags.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

__all__ = ["TransferFunction", "transfer_function"]


def _poly_multiply(*factors: np.ndarray) -> np.ndarray:
    """Product of polynomials given highest-degree-first."""
    result = np.array([1.0])
    for factor in factors:
        result = np.convolve(result, np.asarray(factor, dtype=float))
    return result


def _poly_add(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Sum of two polynomials of possibly different degree."""
    length = max(len(left), len(right))
    padded_left = np.concatenate([np.zeros(length - len(left)), left])
    padded_right = np.concatenate([np.zeros(length - len(right)), right])
    return padded_left + padded_right


@dataclass(frozen=True)
class TransferFunction:
    """``y(s)/u(s) = numerator(s) / denominator(s)``, coefficients highest first.

    The input is the insulin delivery rate in mU/min and the output is glucose
    in mg/dL, matching :class:`~iints.core.control.linear_plant.LinearPlant`.
    """

    numerator: np.ndarray
    denominator: np.ndarray
    factors: Dict[str, float]

    @property
    def relative_degree(self) -> int:
        return int(len(self.denominator) - len(self.numerator))

    def poles(self) -> np.ndarray:
        """Roots of the denominator, slowest first."""
        values = np.roots(self.denominator)
        return values[np.argsort(-values.real)]

    def zeros(self) -> np.ndarray:
        if len(self.numerator) <= 1:
            return np.array([], dtype=complex)
        values = np.roots(self.numerator)
        return values[np.argsort(-values.real)]

    def evaluate(self, s: complex) -> complex:
        """G(s) by Horner evaluation; no linear solve involved."""
        return complex(np.polyval(self.numerator, s) / np.polyval(self.denominator, s))

    def dc_gain(self) -> float:
        """G(0) in mg/dL per sustained mU/min."""
        return float(self.numerator[-1] / self.denominator[-1])

    def dc_gain_per_u_per_h(self) -> float:
        return self.dc_gain() * 1000.0 / 60.0

    def step_response(self, dt_minutes: float, steps: int,
                      amplitude: float = 1.0) -> np.ndarray:
        """Step response by recursion on the discretised difference equation.

        The transfer function is converted to a difference equation with a
        bilinear (Tustin) transform, which preserves the DC gain exactly, so
        this is a check on the long-run value as well as the shape.
        """
        numerator, denominator = self._bilinear(dt_minutes)
        order = len(denominator) - 1
        past_input: np.ndarray = np.zeros(order + 1)
        past_output: np.ndarray = np.zeros(order)
        values = np.empty(steps, dtype=float)
        for index in range(steps):
            past_input = np.roll(past_input, 1)
            past_input[0] = amplitude
            accumulated = float(np.dot(numerator, past_input))
            if order:
                accumulated -= float(np.dot(denominator[1:], past_output))
            current = accumulated / denominator[0]
            if order:
                past_output = np.roll(past_output, 1)
                past_output[0] = current
            values[index] = current
        return values

    def _bilinear(self, dt_minutes: float) -> Tuple[np.ndarray, np.ndarray]:
        """Tustin transform s -> (2/T)(1 - z^-1)/(1 + z^-1)."""
        if not np.isfinite(dt_minutes) or dt_minutes <= 0.0:
            raise ValueError("dt_minutes must be finite and positive")
        rate = 2.0 / float(dt_minutes)
        degree = len(self.denominator) - 1
        numerator = np.zeros(degree + 1)
        denominator = np.zeros(degree + 1)
        for coefficients, target in ((self.numerator, numerator),
                                     (self.denominator, denominator)):
            padded = np.concatenate([
                np.zeros(degree + 1 - len(coefficients)), coefficients])
            for power, coefficient in enumerate(padded):
                # s^(degree-power) -> rate^k (1-z)^k (1+z)^(degree-k)
                k = degree - power
                term = _poly_multiply(
                    *([np.array([1.0, -1.0])] * k),
                    *([np.array([1.0, 1.0])] * (degree - k)))
                target += coefficient * (rate ** k) * term
        return numerator, denominator


def transfer_function(plant) -> TransferFunction:
    """Closed-form ``y(s)/u(s)`` for a :class:`LinearPlant`.

    Read entirely out of the plant's own matrices, so the two cannot drift
    apart: the rate constants come from the diagonal, the forcing from the
    bilinear entries.
    """
    A, C = plant.A, plant.C
    depot_rate = -A[2, 2]                        # 1 / t_max_I
    clearance = -A[4, 4]                         # k_e
    insulin_scale = A[4, 3]                      # 1 / (t_max_I * V_I)
    action_rates = np.array([-A[5, 5], -A[6, 6], -A[7, 7]])      # k_a1..k_a3
    action_gains = np.array([A[5, 4], A[6, 4], A[7, 4]])         # k_b1..k_b3

    a, b = A[0, 0], A[0, 1]
    c, d = A[1, 0], A[1, 1]
    forcing_1 = np.array([A[0, 5], 0.0, A[0, 7]])    # on x1, x2, x3
    forcing_2 = np.array([A[1, 5], A[1, 6], 0.0])

    # shared chain: (s + 1/t)^2 (s + k_e), with the depot gain folded in
    chain_denominator = _poly_multiply(
        np.array([1.0, depot_rate]), np.array([1.0, depot_rate]),
        np.array([1.0, clearance]))
    chain_gain = depot_rate * insulin_scale          # (1/t) * 1/(t V_I)

    glucose_denominator = np.array([1.0, -(a + d), a * d - b * c])

    numerator = np.array([0.0])
    for index in range(3):
        # xi(s)/u(s) = chain_gain * k_bi / [chain_denominator * (s + k_ai)]
        others = [action_rates[other] for other in range(3) if other != index]
        companion = _poly_multiply(*[np.array([1.0, rate]) for rate in others])
        weight = (forcing_1[index] * np.array([1.0, -d])
                  + forcing_2[index] * np.array([b]))
        numerator = _poly_add(
            numerator,
            chain_gain * action_gains[index] * _poly_multiply(weight, companion))

    denominator = _poly_multiply(
        chain_denominator,
        *[np.array([1.0, rate]) for rate in action_rates],
        glucose_denominator)

    numerator = numerator * float(C[0])
    return TransferFunction(
        numerator=numerator, denominator=denominator,
        factors={
            "depot_rate_per_min": float(depot_rate),
            "clearance_per_min": float(clearance),
            "k_a1_per_min": float(action_rates[0]),
            "k_a2_per_min": float(action_rates[1]),
            "k_a3_per_min": float(action_rates[2]),
            "glucose_trace": float(-(a + d)),
            "glucose_determinant": float(a * d - b * c),
        },
    )
