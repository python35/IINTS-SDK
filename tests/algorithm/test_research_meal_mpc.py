import copy
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize

from iints.api.base_algorithm import AlgorithmInput
from iints.core.algorithms.research_meal_mpc import ResearchMealMPC, ResearchMPCConfig
from iints.core.control.linear_plant import linearise
from iints.core.control.meal_observer import MealLinearModel
from iints.core.control.mpc_qp import solve_box_qp
from iints.core.patient.hovorka_model import HovorkaPatientModel
from iints.core.devices.models import PumpModel
from iints.core.simulator import Simulator


@pytest.fixture
def algorithm():
    model = MealLinearModel.from_plant(linearise(HovorkaPatientModel(initial_glucose=120)))
    return ResearchMealMPC(model, ResearchMPCConfig(horizon_steps=12))


def data(time=0, glucose=120, **kwargs):
    return AlgorithmInput(current_glucose=glucose, time_step=5, current_time=time, **kwargs)


def test_equilibrium_delivers_basal_and_does_not_read_oracle(algorithm):
    class Forbidden(dict):
        def get(self, *args):
            raise AssertionError('Hidden state was accessed')
        def __getitem__(self, key):
            raise AssertionError('Hidden state was accessed')
    for t in range(0, 120, 5):
        result = algorithm.predict_insulin(data(t, patient_state=Forbidden()))
        assert result['total_insulin_delivered'] == pytest.approx(.8 * 5 / 60)
        algorithm.record_delivery(result['total_insulin_delivered'], 5)


def test_missing_duplicate_and_wrong_duration_receipts_are_rejected(algorithm):
    algorithm.predict_insulin(data())
    with pytest.raises(RuntimeError, match='Confirmed delivery'):
        algorithm.predict_insulin(data(5))
    with pytest.raises(ValueError):
        algorithm.record_delivery(0, 3)
    algorithm.record_delivery(0, 5)
    with pytest.raises(ValueError):
        algorithm.record_delivery(0, 5)


def test_pump_curtailment_is_used_by_observer(algorithm):
    simulator = Simulator(patient_model=HovorkaPatientModel(initial_glucose=120),
                          algorithm=algorithm, pump_model=PumpModel(dropout_prob=1), time_step=5)
    frame, _ = simulator.run_batch(10)
    assert frame.delivered_insulin_units.sum() == 0
    assert algorithm.get_state()['receipt'] == 0
    assert algorithm.observer.x[2] < 0  # actual interrupted basal, not the requested dose


def test_known_meal_is_added_once_and_decays_instead_of_integrating_forever(algorithm):
    algorithm.predict_insulin(data(carb_intake=60))
    assert algorithm.observer.x[8] == pytest.approx(1)
    algorithm.record_delivery(0, 5)
    algorithm.predict_insulin(data(5))
    assert 0 < algorithm.observer.x[8] < 1


@pytest.mark.parametrize('glucose', [50, np.nan, np.inf, -1])
def test_invalid_or_low_cgm_suspends_without_nonfinite_output(algorithm, glucose):
    result = algorithm.predict_insulin(data(glucose=glucose))
    assert result['total_insulin_delivered'] == 0
    assert np.isfinite(algorithm.observer.x).all()


def test_optimizer_agrees_with_independent_scipy_solution(algorithm):
    algorithm.observer.x[0] = 20 / algorithm.model.C[0]
    algorithm.observer.announce_meal(30)
    problem = algorithm._problem(5)
    ours = solve_box_qp(problem, tolerance=1e-11, max_iterations=5000)
    independent = minimize(problem.objective, np.zeros(12), jac=problem.gradient,
                           bounds=list(zip(problem.lower, problem.upper)), method='L-BFGS-B',
                           options={'ftol': 1e-13, 'gtol': 1e-9, 'maxiter': 2000})
    assert independent.success
    assert ours.kkt_residual < 1e-5
    assert ours.objective == pytest.approx(independent.fun, rel=1e-9, abs=1e-6)


def test_guard_only_reduces_and_reports_unavoidable_floor_crossing(algorithm):
    algorithm.observer.x[0] = -50 / algorithm.model.C[0]
    rate, lower, unavoidable = algorithm._guard(2., 5)
    assert rate == 0 and unavoidable and lower < algorithm.config.guard_floor_mgdl
    algorithm.observer.x[:] = 0
    for proposed in (0, .2, 1, 4):
        rate, _, _ = algorithm._guard(proposed, 5)
        assert 0 <= rate <= proposed


def test_receipt_snapshot_json_roundtrip_and_reset(algorithm):
    algorithm.predict_insulin(data(carb_intake=15))
    algorithm.record_delivery(.02, 5)
    state = json.loads(json.dumps(algorithm.get_state()))
    clone = ResearchMealMPC(algorithm.model, algorithm.config)
    clone.set_state(state)
    expected = algorithm.predict_insulin(data(5, 125))
    observed = clone.predict_insulin(data(5, 125))
    assert observed['total_insulin_delivered'] == pytest.approx(expected['total_insulin_delivered'], abs=1e-12)
    assert clone.observer.x == pytest.approx(algorithm.observer.x, abs=1e-12)
    bad = copy.deepcopy(state)
    bad['P'][0][0] = -1
    with pytest.raises(ValueError):
        clone.set_state(bad)
    algorithm.reset()
    assert algorithm.get_state()['last_time'] is None


def test_nonconverged_optimizer_cannot_issue_its_candidate(algorithm):
    config = replace(algorithm.config, solver_iterations=1, kkt_tolerance=1e-16)
    strict = ResearchMealMPC(algorithm.model, config)
    result = strict.predict_insulin(data(glucose=121))
    assert result['total_insulin_delivered'] == 0
    assert result['research_telemetry']['reason'] == 'optimizer_not_certified_suspend'


@pytest.mark.parametrize('tau,phi', [(5., 0.), (0., .5), (5., .5)])
def test_sensor_augmented_snapshot_and_equilibrium(algorithm, tau, phi):
    config = replace(algorithm.config, sensor_tau_minutes=tau, noise_ar1_phi=phi)
    original = ResearchMealMPC(algorithm.model, config)
    for t in range(0, 30, 5):
        result = original.predict_insulin(data(t))
        assert result['total_insulin_delivered'] == pytest.approx(.8 * 5 / 60)
        original.record_delivery(result['total_insulin_delivered'], 5)
    clone = ResearchMealMPC(algorithm.model, config)
    clone.set_state(json.loads(json.dumps(original.get_state())))
    a, b = original.predict_insulin(data(30, 125)), clone.predict_insulin(data(30, 125))
    assert a['total_insulin_delivered'] == pytest.approx(b['total_insulin_delivered'], abs=1e-12)
    assert original.observer.x == pytest.approx(clone.observer.x, abs=1e-12)
    with pytest.raises(ValueError, match='model/configuration'):
        algorithm.set_state(clone.get_state())


def test_history_guard_blocks_unknown_start_and_uses_confirmed_receipts(algorithm):
    unknown = ResearchMealMPC(algorithm.model, replace(algorithm.config, history_guard_enabled=True))
    for t in (0, 5, 10):
        result = unknown.predict_insulin(data(t, glucose=180))
        assert result['total_insulin_delivered'] == 0
        assert result['research_telemetry']['reason'] == 'unknown_insulin_history_suspend'
        unknown.record_delivery(0, 5)
    known = ResearchMealMPC(algorithm.model, replace(algorithm.config,
        history_guard_enabled=True, history_known_basal=True))
    known.predict_insulin(data())
    known.record_delivery(1.5, 5)  # manual override: ledger must include the larger actual dose
    before = known.delivery_history.state.copy()
    result = known.predict_insulin(data(5))
    assert result['total_insulin_delivered'] == 0
    assert known.delivery_history.state == pytest.approx(before)
    assert known.delivery_history.confirmed_units == 1.5


def test_history_guard_snapshot_mid_interval_preserves_budget_and_origin(algorithm):
    cfg = replace(algorithm.config, history_guard_enabled=True, history_known_basal=True)
    original = ResearchMealMPC(algorithm.model, cfg)
    original.predict_insulin(data(100))
    waiting = original.get_state()
    clone = ResearchMealMPC(algorithm.model, cfg)
    clone.set_state(json.loads(json.dumps(waiting)))
    for instance in [original, clone]:
        instance.record_delivery(.3, 5)
    expected = original.predict_insulin(data(105, 140))
    observed = clone.predict_insulin(data(105, 140))
    assert expected['total_insulin_delivered'] == pytest.approx(observed['total_insulin_delivered'])
    bad = copy.deepcopy(clone.get_state())
    bad['delivery_history']['elapsed_minutes'] += 5
    with pytest.raises(ValueError, match='timeline'):
        clone.set_state(bad)


def test_simulator_passes_history_ceiling_to_actual_pump(algorithm):
    class SmallBudget(ResearchMealMPC):
        def predict_insulin(self, data):
            result = super().predict_insulin(data)
            result['delivery_ceiling_units'] = .016
            return result
    cfg = replace(algorithm.config, history_guard_enabled=True, history_known_basal=True)
    controller = SmallBudget(algorithm.model, cfg)
    sim = Simulator(patient_model=HovorkaPatientModel(initial_glucose=120), algorithm=controller,
        pump_model=PumpModel(quantization_units=.01, delivery_noise_std=.2, seed=19), time_step=5)
    frame, _ = sim.run_batch(10)
    assert frame.delivered_insulin_units.max() <= .016
    assert controller.delivery_history.confirmed_units == pytest.approx(frame.delivered_insulin_units.sum())


def test_outlier_innovation_suspends_and_quarantines_observer_state(algorithm):
    # Warm up one equilibrium step at 120 mg/dL
    res0 = algorithm.predict_insulin(data(0, glucose=120.0))
    algorithm.record_delivery(res0['total_insulin_delivered'], 5)
    x_before = algorithm.observer.x.copy()
    p_before_predict = algorithm.observer.P.copy()
    assert p_before_predict is not None

    # Inject unphysical >6 sigma CGM jump (120 -> 230 mg/dL in 5 min with 0 carbs)
    res_spike = algorithm.predict_insulin(data(5, glucose=230.0))
    assert res_spike['total_insulin_delivered'] == 0.0
    assert res_spike['research_telemetry']['reason'] == 'model_mismatch_suspend'
    assert res_spike['research_telemetry']['innovation_quarantined'] is True
    # Rejected sensor glitch must NOT corrupt state estimate or hallucinate latent carbs
    assert algorithm.observer.x == pytest.approx(x_before, abs=1e-9)
    assert res_spike['research_telemetry']['latent_meal_g'] == pytest.approx(0.0, abs=1e-9)

    # Next clean observation at 120 mg/dL resumes near basal (only tiny missed-basal compensation, no phantom bolus)
    algorithm.record_delivery(0.0, 5)
    res_recover = algorithm.predict_insulin(data(10, glucose=120.0))
    assert res_recover['research_telemetry']['innovation_quarantined'] is False
    assert res_recover['research_telemetry']['latent_meal_g'] == pytest.approx(0.0, abs=1e-4)
    assert res_recover['total_insulin_delivered'] == pytest.approx(.8 * 5 / 60, abs=0.01)
