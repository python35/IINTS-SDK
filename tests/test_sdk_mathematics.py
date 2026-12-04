"""Analytical & numerical verification suite for the upgraded mathematical primitives
across `iints.analysis.glycemic_math`, `iints.research.statistics`, `iints.forecasting`,
and `iints.sdk2`."""

from __future__ import annotations

import numpy as np
import pytest

from iints.analysis.glycemic_math import (
    KOVATCHEV_ZERO_RISK_MGDL,
    ar2_wold_forecast_std,
    bartlett_effective_sample_size,
    exact_foh_first_order_filter,
    gaussian_crps,
    glycemic_risk_indices,
    glycemic_risk_rmse,
    kovatchev_point_risk,
    kovatchev_symmetrize,
    project_ar2_schur_stable,
    trapezoidal_time_in_bands,
    van_loan_discretize_lti,
    winkler_interval_score,
)
from iints.forecasting.models.gru import GRUGlucosePredictor
from iints.forecasting.models.persistence import PersistencePredictor
from iints.forecasting.models.ridge import RidgeCGMPredictor
from iints.forecasting.models.tcn import TCNGlucosePredictor
from iints.research.statistics import (
    bca_bootstrap_ci,
    benjamini_hochberg_fdr,
    exact_paired_permutation_p,
    hodges_lehmann_location,
    matched_rank_biserial,
)


def test_kovatchev_manifold_zero_point_and_asymmetric_jacobian() -> None:
    # Exact zero-risk euglycemic fixed point (~112.5088 mg/dL)
    assert abs(float(kovatchev_symmetrize([KOVATCHEV_ZERO_RISK_MGDL])[0])) < 1e-13
    assert abs(float(kovatchev_point_risk([KOVATCHEV_ZERO_RISK_MGDL])[0])) < 1e-13

    # Strict monotonicity and clinical hypo/hyper symmetry around [70, 180] mg/dL
    f_70 = float(kovatchev_symmetrize([70.0])[0])
    f_180 = float(kovatchev_symmetrize([180.0])[0])
    assert f_70 < 0.0 < f_180
    assert abs(abs(f_70) - abs(f_180)) < 0.05

    # A 25 mg/dL error in hypoglycemia (50 vs 75) MUST carry much larger risk-space
    # metric distance than an identical 25 mg/dL error in hyperglycemia (200 vs 225).
    err_hypo = glycemic_risk_rmse([50.0], [75.0])
    err_hyper = glycemic_risk_rmse([200.0], [225.0])
    assert err_hypo > 3.0 * err_hyper

    idx = glycemic_risk_indices([58.0, 65.0, 112.5, 210.0, 260.0])
    assert idx["lbgi"] > 0.0 and idx["hbgi"] > 0.0
    assert idx["bgri"] == pytest.approx(idx["lbgi"] + idx["hbgi"])


def test_trapezoidal_continuous_time_tir_exact_root_crossings_and_gaps() -> None:
    # Linear ramp from 60 -> 80 mg/dL over 10 minutes crosses 70.0 at t = 5.0 min:
    # exact 50% in [54, 70) and 50% in [70, 180], whereas sample counting at {60, 80}
    # depends on endpoint conventions and ignores uneven spacing.
    bands = trapezoidal_time_in_bands([0.0, 10.0], [60.0, 80.0])
    assert bands["low_54_70_pct"] == pytest.approx(50.0, abs=1e-12)
    assert bands["tir_70_180_pct"] == pytest.approx(50.0, abs=1e-12)
    total_pct = sum(
        bands[k]
        for k in ("vlow_lt_54_pct", "low_54_70_pct", "tir_70_180_pct", "high_180_250_pct", "vhigh_gt_250_pct")
    )
    assert total_pct == pytest.approx(100.0, abs=1e-11)

    # A 60-minute dropout gap (> max_gap_minutes=20) must NOT be interpolated across
    gappy = trapezoidal_time_in_bands(
        [0.0, 5.0, 65.0, 70.0],
        [110.0, 120.0, 260.0, 270.0],
        max_gap_minutes=20.0,
    )
    assert gappy["integrated_minutes"] == pytest.approx(10.0, abs=1e-12)
    assert gappy["tir_70_180_pct"] == pytest.approx(50.0, abs=1e-12)
    assert gappy["vhigh_gt_250_pct"] == pytest.approx(50.0, abs=1e-12)


def test_geyer_bartlett_effective_sample_size_white_noise_vs_ar1() -> None:
    rng = np.random.default_rng(12345)
    n = 4000
    white = rng.normal(0.0, 1.0, size=n)
    n_eff_white = bartlett_effective_sample_size(white)
    assert 0.70 * n <= n_eff_white <= n

    # AR(1) with phi = 0.8 has theoretical tau_int = (1 + phi)/(1 - phi) = 9.0 -> N_eff ~ N / 9
    phi = 0.8
    ar1 = np.empty(n, dtype=float)
    ar1[0] = rng.normal()
    for k in range(1, n):
        ar1[k] = phi * ar1[k - 1] + np.sqrt(1.0 - phi * phi) * rng.normal()
    n_eff_ar1 = bartlett_effective_sample_size(ar1, max_lag=60)
    assert (n / 13.5) <= n_eff_ar1 <= (n / 6.0)


def test_winkler_and_gaussian_crps_proper_scoring_identities() -> None:
    # As std -> 0, Gaussian CRPS equals MAE exactly
    y_t = np.array([90.0, 120.0, 165.0])
    y_p = np.array([100.0, 115.0, 150.0])
    assert gaussian_crps(y_t, y_p, np.zeros_like(y_t)) == pytest.approx(float(np.mean(np.abs(y_t - y_p))))

    # Properness: true generating std (sigma=10) achieves lower expected CRPS than misspecified sigma=2 or sigma=40
    rng = np.random.default_rng(7)
    truth = rng.normal(120.0, 10.0, size=5000)
    mu = np.full_like(truth, 120.0)
    c_true = gaussian_crps(truth, mu, np.full_like(truth, 10.0))
    c_narrow = gaussian_crps(truth, mu, np.full_like(truth, 2.0))
    c_wide = gaussian_crps(truth, mu, np.full_like(truth, 40.0))
    assert c_true < c_narrow and c_true < c_wide

    # Winkler score penalizes out-of-interval violations with weight 2/alpha
    assert winkler_interval_score([100.0], [90.0], [110.0], alpha=0.10) == pytest.approx(20.0)
    assert winkler_interval_score([85.0], [90.0], [110.0], alpha=0.10) == pytest.approx(20.0 + 20.0 * 5.0)


def test_exact_foh_van_loan_and_schur_wold_lti_identities() -> None:
    # 1. Exact FOH filter on a linear glucose ramp u(t) = 100 + 2*t with tau = 8 min:
    #    Initialized at steady-state lag y(0) = u(0) - tau * v = 84, y(t_k) must equal u(t_k) - 16 to 1e-12!
    dt, tau, slope = 5.0, 8.0, 2.0
    t = np.arange(30, dtype=float) * dt
    u = 100.0 + slope * t
    y = exact_foh_first_order_filter(u, dt=dt, tau=tau, y0=100.0 - tau * slope)
    np.testing.assert_allclose(y, u - tau * slope, atol=1e-12)

    # 2. Van Loan exact Ornstein-Uhlenbeck discretization: dx = -lam*x*dt + sigma*dW
    lam, sigma = 0.18, 3.5
    a_d, q_d = van_loan_discretize_lti([[-lam]], [[sigma ** 2]], dt=5.0)
    expected_a = np.exp(-lam * 5.0)
    expected_q = (sigma ** 2) * (1.0 - np.exp(-2.0 * lam * 5.0)) / (2.0 * lam)
    assert a_d[0, 0] == pytest.approx(expected_a, rel=1e-13)
    assert q_d[0, 0] == pytest.approx(expected_q, rel=1e-13)

    # 3. Schur stability projection & Wold multi-step variance boundedness
    r, m = project_ar2_schur_stable(0.25, 1.4)  # unstable raw inputs
    comp = np.array([[1.0 + r + m, -m], [1.0, 0.0]])
    eigvals = np.linalg.eigvals(comp)
    assert float(np.max(np.abs(eigvals))) < 1.0

    sds = ar2_wold_forecast_std(-0.04, 0.45, innov_sd=5.0, max_steps=200)
    assert np.all(np.diff(sds) >= -1e-15)  # monotone non-decreasing with horizon
    # Stationary process variance must plateau rather than diverge like sqrt(k)
    assert sds[-1] - sds[-2] < 1e-2


def test_svd_gcv_ridge_ill_conditioned_and_split_conformal_coverage() -> None:
    rng = np.random.default_rng(99)
    n_tr, n_cal, n_te, d = 300, 200, 400, 12
    base = rng.normal(130.0, 25.0, size=(n_tr + n_cal + n_te, 1))
    # Strongly collinear 12-step CGM lags (condition number > 1e5 if unregularized)
    steps = np.cumsum(rng.normal(0.0, 2.5, size=(n_tr + n_cal + n_te, d)), axis=1)
    X = np.clip(base + steps, 40.0, 380.0)
    raw_w = np.linspace(-0.2, 1.2, d)
    true_w = raw_w / np.sum(raw_w)  # unit gain -> physiological [50, 400] mg/dL target scale
    y = 8.0 + X @ true_w + rng.normal(0.0, 8.0, size=len(X))

    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_cal, y_cal = X[n_tr : n_tr + n_cal], y[n_tr : n_tr + n_cal]
    X_te, y_te = X[n_tr + n_cal :], y[n_tr + n_cal :]

    # Without validation set -> uses exact Golub-Heath-Wahba GCV
    ridge_gcv = RidgeCGMPredictor().fit(X_tr, y_tr)
    assert ridge_gcv.selection_criterion == "golub_heath_wahba_gcv"
    assert 1.0 <= ridge_gcv.effective_dof <= d + 1.0

    # Verify SVD solution matches exact analytical Tikhonov normal solution at moderate alpha
    ridge_fixed = RidgeCGMPredictor(alpha_grid=(10.0,)).fit(X_tr, y_tr, X_cal, y_cal)
    z_tr = ridge_fixed.scaler.transform(X_tr)
    design = np.column_stack([np.ones(len(z_tr)), z_tr])
    pen = 10.0 * np.eye(d + 1)
    pen[0, 0] = 0.0
    w_ref = np.linalg.solve(design.T @ design + pen, design.T @ y_tr)
    assert ridge_fixed.intercept == pytest.approx(float(w_ref[0]), abs=1e-10)
    np.testing.assert_allclose(ridge_fixed.coef, w_ref[1:], atol=1e-10)

    # Split conformal 90% coverage guarantee on exchangeable held-out test data
    _, lo, hi = ridge_fixed.predict_intervals(X_te)
    assert lo is not None and hi is not None
    emp_cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
    assert 0.84 <= emp_cov <= 0.98

    # Persistence, GRU, and TCN checkpoints preserve conformal intervals
    for model in (
        PersistencePredictor().fit(X_tr, y_tr, X_cal, y_cal),
        GRUGlucosePredictor(hidden_size=8, max_epochs=3, backend="numpy", seed=7).fit(X_tr, y_tr, X_cal, y_cal),
        TCNGlucosePredictor(channels=6, max_epochs=3, backend="numpy", seed=7).fit(X_tr, y_tr, X_cal, y_cal),
    ):
        ckpt = model.to_checkpoint_dict()
        restored = model.__class__.from_checkpoint_dict(ckpt)
        recs = restored.predict_records(X_te[:3], ["t0", "t1", "t2"])
        assert all(r.lower_90_mgdl is not None and r.upper_90_mgdl is not None for r in recs)
        assert all(r.lower_90_mgdl <= r.predicted_glucose_mgdl <= r.upper_90_mgdl for r in recs)  # type: ignore[operator]


def test_exact_nonparametric_statistics_bca_permutation_and_hodges_lehmann() -> None:
    # 12 paired subject deltas where all 12 subjects improved -> exact 2^12 permutation p = 2 / 4096 = 1 / 2048
    deltas = -np.array([1.2, 2.4, 0.8, 3.1, 1.9, 2.7, 4.0, 1.5, 2.2, 0.9, 3.3, 1.7])
    p_exact = exact_paired_permutation_p(deltas)
    assert p_exact == pytest.approx(2.0 / 4096.0, rel=1e-12)
    assert matched_rank_biserial(deltas) == pytest.approx(-1.0, abs=1e-12)

    hl = hodges_lehmann_location(np.array([1.0, 2.0, 6.0]))
    # Walsh averages of [1, 2, 6]: (1, 1.5, 3.5, 2, 4, 6) -> sorted [1, 1.5, 2, 3.5, 4, 6] -> median = 2.75
    assert hl == pytest.approx(2.75, abs=1e-12)

    lo, hi = bca_bootstrap_ci(deltas, confidence=0.95, n_boot=3000, seed=42)
    assert lo < float(np.mean(deltas)) < hi < 0.0

    fdr = benjamini_hochberg_fdr([0.005, 0.012, 0.20])
    assert fdr == pytest.approx([0.015, 0.018, 0.20])
