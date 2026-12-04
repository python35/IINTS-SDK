"""Independent receipt-driven insulin-effect budget for simulation research.

Three serial positive compartments implement an Erlang-3 action kernel.
This is an explicit research assumption, not a validated human IOB curve.
CGM and meal estimates never modify the delivery ledger.
"""
from functools import lru_cache
import numpy as np
from scipy.linalg import expm


class InsulinActionLedger:
    def __init__(self, basal_u_per_h: float, tau_minutes=(40., 60., 90.), *, known_basal_history=False):
        if not np.isfinite(basal_u_per_h) or basal_u_per_h < 0:
            raise ValueError('Basal rate must be finite and nonnegative')
        taus = np.asarray(tau_minutes, dtype=float)
        if taus.ndim != 1 or len(taus) == 0 or not np.isfinite(taus).all() or (taus <= 0).any():
            raise ValueError('Action time constants must be finite and positive')
        if not isinstance(known_basal_history, bool):
            raise ValueError('History declaration must be boolean')
        self.basal_u_per_h = float(basal_u_per_h)
        self.taus = taus.copy()
        self.reference = np.repeat((taus * basal_u_per_h / 60)[:, None], 3, axis=1)
        self.state = self.reference.copy() if known_basal_history else np.zeros_like(self.reference)
        self.known_history = known_basal_history
        self.elapsed_minutes = 0.
        self.confirmed_units = 0.

    @staticmethod
    @lru_cache(maxsize=128)
    def transition(tau, minutes):
        block = np.zeros((4, 4))
        block[:3, :3] = (np.diag([-1., -1., -1.]) + np.diag([1., 1.], -1)) / tau
        block[0, 3] = 1.
        matrix = expm(block * minutes)
        return matrix[:3, :3], matrix[:3, 3]

    def record_interval(self, delivered_units: float, minutes: float):
        if not np.isfinite(delivered_units) or delivered_units < 0:
            raise ValueError('Confirmed dose must be finite and nonnegative')
        if not np.isfinite(minutes) or minutes <= 0:
            raise ValueError('Interval must be finite and positive')
        for i, tau in enumerate(self.taus):
            A, B = self.transition(float(tau), float(minutes))
            self.state[i] = A @ self.state[i] + B * delivered_units / minutes
        self.elapsed_minutes += minutes
        self.confirmed_units += delivered_units

    @property
    def excess_remaining_units(self):
        """Signed net remaining effect versus an uninterrupted basal reference."""
        return (self.state - self.reference).sum(axis=1)

    def screen(self, proposed_units, glucose_lower_mgdl, *, isf_upper, floor_mgdl):
        values = (proposed_units, glucose_lower_mgdl, isf_upper, floor_mgdl)
        if not all(np.isfinite(v) for v in values) or proposed_units < 0 or isf_upper <= 0:
            raise ValueError('Budget inputs must be finite with positive sensitivity')
        if not self.known_history:
            return 0., dict(history_known=False, history_budget_units=0.,
                            history_excess_units=None, history_limit_reason='unknown_insulin_history')
        # Do not turn an assumed basal deficit into credit for a larger dose.
        excess = max(0., float(self.excess_remaining_units.max()))
        budget = max(0., (glucose_lower_mgdl - floor_mgdl) / isf_upper - excess)
        return min(float(proposed_units), budget), dict(history_known=True,
            history_budget_units=budget, history_excess_units=excess,
            history_limit_reason='conditional_remaining_effect_budget')

    def get_state(self):
        return dict(basal_u_per_h=self.basal_u_per_h, tau_minutes=self.taus.tolist(),
                    state=self.state.tolist(), known_history=self.known_history,
                    elapsed_minutes=self.elapsed_minutes, confirmed_units=self.confirmed_units)

    def set_state(self, value):
        if value.get('basal_u_per_h') != self.basal_u_per_h or value.get('tau_minutes') != self.taus.tolist():
            raise ValueError('History model does not match')
        state = np.asarray(value['state'], dtype=float)
        elapsed, confirmed = value['elapsed_minutes'], value['confirmed_units']
        if (state.shape != self.state.shape or not np.isfinite(state).all() or (state < 0).any()
                or not isinstance(value['known_history'], bool)
                or not np.isfinite(elapsed) or elapsed < 0 or not np.isfinite(confirmed) or confirmed < 0):
            raise ValueError('Invalid insulin history snapshot')
        self.state = state.copy()
        self.known_history = value['known_history']
        self.elapsed_minutes, self.confirmed_units = float(elapsed), float(confirmed)
