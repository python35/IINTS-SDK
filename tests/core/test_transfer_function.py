"""The closed-form transfer function must agree with the state space exactly.

It is derived from the cascade structure rather than by inverting ``sI - A``,
so agreement is a real check: two independent routes to the same object. The
DC gain and the poles must match to machine precision; the step responses need
only match to the difference between the two discretisations, which is stated
rather than hidden.
"""
from __future__ import annotations

import numpy as np
import pytest

from iints.core.control.linear_plant import linearise
from iints.core.control.transfer_function import transfer_function
from iints.core.patient.hovorka_model import HovorkaPatientModel

ISF, TARGET, BASAL = 50.0, 120.0, 0.8


@pytest.fixture(scope="module")
def plant():
    return linearise(HovorkaPatientModel(
        insulin_sensitivity=ISF, initial_glucose=TARGET,
        basal_insulin_rate=BASAL, max_glucose_rate_mgdl_per_min=10.0))


@pytest.fixture(scope="module")
def tf(plant):
    return transfer_function(plant)


def test_the_relative_degree_is_five(tf):
    """Two depots, the plasma pool, one action and the glucose pair."""
    assert tf.relative_degree == 5


def test_the_dc_gain_agrees_with_the_state_space(plant, tf):
    assert tf.dc_gain_per_u_per_h() == pytest.approx(
        plant.dc_gain_per_u_per_h(), rel=1e-12)
    assert tf.dc_gain() < 0.0


def test_the_poles_agree_with_the_state_space(plant, tf):
    assert np.allclose(np.sort_complex(tf.poles()),
                       np.sort_complex(plant.poles()), atol=1e-9)


def test_every_pole_and_zero_is_in_the_left_half_plane(tf):
    """No unstable zero, so no fundamental limit from non-minimum phase."""
    assert np.all(tf.poles().real < 0.0)
    zeros = tf.zeros()
    assert len(zeros) == 3
    assert np.all(zeros.real < 0.0), zeros
    assert np.all(np.abs(zeros.imag) < 1e-12), zeros


def test_the_named_rate_constants_appear_as_poles(plant, tf):
    """The factorisation claims each chain stage contributes one pole."""
    named = [tf.factors[key] for key in
             ("depot_rate_per_min", "clearance_per_min",
              "k_a1_per_min", "k_a2_per_min", "k_a3_per_min")]
    poles = tf.poles().real
    for rate in named:
        assert np.any(np.abs(poles + rate) < 1e-8 * max(rate, 1.0)), (rate, poles)


def test_the_step_responses_agree_to_the_discretisation_difference(plant, tf):
    """ZOH on the state space against Tustin on the transfer function.

    These are two different discretisations, so they are not expected to be
    identical; they are expected to stay within a fraction of a mg/dL of each
    other over twelve hours and to share the same long-run direction.
    """
    Ad, Bd = plant.discretise(5.0)
    state = np.zeros(plant.order)
    state_space = []
    for _ in range(144):
        state = np.einsum("ij,j->i", Ad, state) + Bd
        state_space.append(float(np.dot(plant.C, state)))
    tustin = tf.step_response(5.0, 144, amplitude=1.0)

    difference = np.max(np.abs(np.array(state_space) - tustin))
    assert difference < 0.5, difference
    assert state_space[-1] < 0.0 and tustin[-1] < 0.0


def test_evaluating_at_zero_reproduces_the_dc_gain(tf):
    assert tf.evaluate(0.0).real == pytest.approx(tf.dc_gain(), rel=1e-12)


def test_the_magnitude_rolls_off_at_the_relative_degree(tf):
    """Far above the fastest pole the slope must be -5 decades per decade."""
    high = 10.0                      # rad/min, well past every pole
    first = abs(tf.evaluate(1j * high))
    second = abs(tf.evaluate(1j * high * 10.0))
    decades = np.log10(first / second)
    assert abs(decades - tf.relative_degree) < 0.05, decades
