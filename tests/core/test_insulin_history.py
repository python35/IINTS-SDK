import copy
import json
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from iints.core.control.insulin_history import InsulinActionLedger


@pytest.mark.parametrize('tau', [40., 60., 90.])
def test_impulse_remaining_effect_matches_analytic_erlang_survival(tau):
    ledger = InsulinActionLedger(0., (tau,), known_basal_history=True)
    ledger.state[0, 0] = 1.  # analytical unit impulse, not a runtime dose API
    for t in [1., 5., 55., 240., 720.]:
        A, _ = ledger.transition(tau, t)
        remaining = (A @ np.array([1., 0., 0.])).sum()
        z = t / tau
        assert remaining == pytest.approx(np.exp(-z) * (1 + z + z*z/2), abs=1e-12)
    area, _ = quad(lambda t: t*t * np.exp(-t/tau) / (2*tau**3), 0, np.inf)
    assert area == pytest.approx(1, abs=1e-10)


@pytest.mark.parametrize('dt', [1., 3., 5., 15.])
def test_uniform_delivery_matches_independent_ode_and_convolution(dt):
    ledger = InsulinActionLedger(0., (60.,), known_basal_history=True)
    ledger.record_interval(.3, dt)
    expected = solve_ivp(lambda t, x: np.array([.3/dt-x[0]/60,
        (x[0]-x[1])/60, (x[1]-x[2])/60]), (0, dt), np.zeros(3),
        method='DOP853', rtol=1e-12, atol=1e-13).y[:, -1]
    assert ledger.state[0] == pytest.approx(expected, abs=1e-11)
    def survival(age):
        z = age/60
        return np.exp(-z)*(1+z+z*z/2)
    integral, _ = quad(lambda s: .3/dt * survival(dt-s), 0, dt)
    assert ledger.excess_remaining_units[0] == pytest.approx(integral, abs=1e-11)


def test_segmentation_and_basal_equilibrium_are_invariant():
    whole = InsulinActionLedger(.8, known_basal_history=True)
    parts = InsulinActionLedger(.8, known_basal_history=True)
    whole.record_interval(.3, 15)
    for dt in [1, 3, 5, 6]:
        parts.record_interval(.3*dt/15, dt)
    assert whole.state == pytest.approx(parts.state, abs=1e-12)
    steady = InsulinActionLedger(.8, known_basal_history=True)
    for _ in range(100):
        steady.record_interval(.8*5/60, 5)
    assert steady.excess_remaining_units == pytest.approx(np.zeros(3), abs=1e-12)


def test_actual_delivery_only_and_unknown_past_never_self_certifies():
    unknown = InsulinActionLedger(.8)
    for _ in range(100):
        unknown.record_interval(0, 5)
    approved, info = unknown.screen(.3, 300, isf_upper=75, floor_mgdl=80)
    assert approved == 0 and not info['history_known']
    known = InsulinActionLedger(.8, known_basal_history=True)
    before = known.state.copy()
    known.record_interval(0, 5)
    assert known.state.sum() < before.sum()
    assert known.confirmed_units == 0


def test_budget_is_monotone_and_does_not_credit_basal_deficits():
    ledger = InsulinActionLedger(0., known_basal_history=True)
    ledger.record_interval(1., 5)
    zero, _ = ledger.screen(.3, 120, isf_upper=75, floor_mgdl=80)
    assert zero == 0
    ledger = InsulinActionLedger(.8, known_basal_history=True)
    for _ in range(100):
        ledger.record_interval(0, 5)
    for glucose in [80, 90, 120, 200]:
        approved, _ = ledger.screen(.3, glucose, isf_upper=75, floor_mgdl=80)
        assert 0 <= approved <= min(.3, max(0, (glucose-80)/75)) + 1e-12


def test_history_roundtrip_and_corrupt_or_mismatched_snapshot_rejected():
    ledger = InsulinActionLedger(.8, known_basal_history=True)
    ledger.record_interval(.3, 5)
    state = json.loads(json.dumps(ledger.get_state()))
    clone = InsulinActionLedger(.8)
    clone.set_state(state)
    assert clone.state == pytest.approx(ledger.state)
    bad = copy.deepcopy(state)
    bad['state'][0][0] = -1
    with pytest.raises(ValueError):
        clone.set_state(bad)
    with pytest.raises(ValueError):
        InsulinActionLedger(.9).set_state(state)


@pytest.mark.parametrize('tau', [(), (-1,), (np.nan,)])
def test_bad_action_constants_rejected(tau):
    with pytest.raises(ValueError):
        InsulinActionLedger(.8, tau)


def test_pump_ceiling_survives_quantisation_and_actuation_noise():
    from iints.core.devices.models import PumpModel
    pump = PumpModel(quantization_units=.01, delivery_noise_std=.2, step_error_probability=.3, seed=19)
    for cap in [0., .004, .016, .123, .975]:
        for _ in range(200):
            result = pump.deliver(.8, 5, ceiling_units=cap)
            assert 0 <= result.delivered_units <= cap + 1e-12
            assert result.delivered_units/.01 == pytest.approx(round(result.delivered_units/.01), abs=1e-10)
    configured = PumpModel(quantization_units=.01, max_units_per_step=.05)
    assert configured.deliver(1, 5, ceiling_units=.2).delivered_units <= .05


@pytest.mark.parametrize('cap', [-1., np.nan, np.inf])
def test_pump_rejects_invalid_dynamic_ceiling(cap):
    from iints.core.devices.models import PumpModel
    with pytest.raises(ValueError, match='ceiling_units'):
        PumpModel().deliver(.1, 5, ceiling_units=cap)
