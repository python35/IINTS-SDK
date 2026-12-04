import numpy as np
import pytest
from scipy.integrate import solve_ivp, quad

from iints.core.control.linear_plant import linearise
from iints.core.control.meal_observer import MealLinearModel, MealObserver
from iints.core.patient.hovorka_model import HovorkaPatientModel


@pytest.fixture
def model():
    return MealLinearModel.from_plant(linearise(HovorkaPatientModel(initial_glucose=120)))


def test_two_compartment_meal_matches_analytic_shape_and_mass(model):
    observer = MealObserver(model, meal_noise_g_per_sqrt_min=0)
    observer.announce_meal(60)
    A, B = model.discretise(5)
    for time in range(5, 241, 5):
        observer.predict(model.basal_u_per_h * 5 / 60, 5)
        assert observer.x[8] == pytest.approx(np.exp(-time / 40), abs=1e-12)
        assert observer.x[9] == pytest.approx((time / 40) * np.exp(-time / 40), abs=1e-12)
    area, _ = quad(lambda t: model.bioavailability * 60 * t / 40**2 * np.exp(-t / 40), 0, np.inf)
    assert area == pytest.approx(48.0, abs=1e-8)


def test_exact_discretisation_matches_independent_ode(model):
    rng = np.random.default_rng(20261020)
    state = rng.normal(0, .01, 10)
    state[8] = 1
    for dt in (1, 3, 5, 15):
        A, B = model.discretise(dt)
        expected = solve_ivp(lambda t, x: model.A @ x + model.B * .2,
                             (0, dt), state, method='DOP853', rtol=1e-11, atol=1e-12).y[:, -1]
        assert A @ state + B * .2 == pytest.approx(expected, abs=1e-10)


def test_covariance_stays_symmetric_positive_and_conditions_measurements(model):
    observer = MealObserver(model)
    for i in range(100):
        observer.predict(.8 * 5 / 60, 5)
        prior = float(model.C @ observer.P @ model.C)
        observer.observe(120 + 8 * np.sin(i / 8))
        assert observer.P == pytest.approx(observer.P.T, abs=1e-12)
        assert np.linalg.eigvalsh(observer.P).min() >= -1e-12
        assert float(model.C @ observer.P @ model.C) <= prior + 1e-12


def test_only_confirmed_delivery_enters_insulin_state(model):
    delivered, omitted = MealObserver(model), MealObserver(model)
    delivered.predict(.3, 5)
    omitted.predict(0, 5)
    A, B = model.discretise(5)
    assert delivered.x - omitted.x == pytest.approx(B * .3 * 60 / 5, abs=1e-12)


@pytest.mark.parametrize('value', [-1, np.nan, np.inf])
def test_bad_meal_is_rejected(model, value):
    with pytest.raises(ValueError):
        MealObserver(model).announce_meal(value)


@pytest.mark.parametrize('dt', [1., 3., 5., 15.])
def test_augmented_sensor_transition_matches_independent_ode(model, dt):
    observer = MealObserver(model, sensor_tau_minutes=5, noise_ar1_phi=.5)
    x = np.random.default_rng(8123).normal(0, .01, 12)
    x[8], x[10], x[11] = .5, 12, -3
    A, B = observer.transition(dt)
    expected = solve_ivp(lambda t, z: observer.continuous_A @ z + observer.continuous_B * .3,
                         (0, dt), x, method='DOP853', rtol=1e-12, atol=1e-13).y[:, -1]
    assert A @ x + B * .3 == pytest.approx(expected, abs=1e-10)
    plant_A, plant_B = model.discretise(dt)
    assert A[:10, :10] == pytest.approx(plant_A, abs=1e-12)
    assert B[:10] == pytest.approx(plant_B, abs=1e-12)


def test_sensor_lag_observes_interstitial_not_blood_glucose(model):
    observer = MealObserver(model, sensor_tau_minutes=5)
    observer.x[0], observer.x[10] = 30 / model.C[0], 10
    observer.observe(130)
    assert observer.innovation == pytest.approx(0)
    assert model.glucose_mgdl + model.C @ observer.x[:10] == pytest.approx(150)


@pytest.mark.parametrize('dt', [1., 3., 5., 15.])
def test_colored_noise_keeps_stationary_variance_at_partial_steps(model, dt):
    observer = MealObserver(model, sensor_tau_minutes=5, noise_ar1_phi=.5)
    observer.x[11] = 4
    for _ in range(50):
        observer.predict(model.basal_u_per_h * dt / 60, dt)
        assert observer.P[11, 11] == pytest.approx(64, abs=1e-10)
        assert np.linalg.eigvalsh(observer.P).min() >= -1e-10
    assert observer.x[11] == pytest.approx(4 * .5 ** (50 * dt / 5), abs=1e-12)


def test_augmented_filter_joseph_update_and_actual_delivery(model):
    delivered = MealObserver(model, sensor_tau_minutes=5, noise_ar1_phi=.5)
    omitted = MealObserver(model, sensor_tau_minutes=5, noise_ar1_phi=.5)
    delivered.predict(.3, 5)
    omitted.predict(0, 5)
    _, B = delivered.transition(5)
    assert delivered.x - omitted.x == pytest.approx(B * .3 * 12, abs=1e-12)
    for i in range(100):
        delivered.predict(.04, 5)
        C = delivered.measurement_C
        prior = C @ delivered.P @ C
        delivered.observe(120 + 8 * np.sin(i / 8))
        assert C @ delivered.P @ C <= prior + 1e-10
        assert delivered.P == pytest.approx(delivered.P.T, abs=1e-10)
        assert np.linalg.eigvalsh(delivered.P).min() >= -1e-10


@pytest.mark.parametrize('kwargs', [dict(sensor_tau_minutes=-1), dict(sensor_tau_minutes=np.nan),
                                      dict(noise_ar1_phi=-.1), dict(noise_ar1_phi=1)])
def test_invalid_sensor_dynamics_are_rejected(model, kwargs):
    with pytest.raises(ValueError):
        MealObserver(model, **kwargs)
