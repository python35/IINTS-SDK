"""Rigorous mathematical primitives for glycemic risk geometry, continuous-time
trajectory integration, proper probabilistic scoring, time-series effective
sample size, and exact continuous-discrete stochastic linear systems.

References
----------
1. Kovatchev BP, Cox DJ, Gonder-Frederick LA, Clarke W. Symmetrization of the
   blood glucose measurement scale and its applications. Diabetes Care.
   1997;20(11):1655-1658.
2. Geyer CJ. Practical Markov chain Monte Carlo. Statistical Science.
   1992;7(4):473-483. (Initial positive & monotone sequence estimator for
   asymptotic variance and effective sample size.)
3. Gneiting T, Raftery AE. Strictly proper scoring rules, prediction, and
   estimation. J Am Stat Assoc. 2007;102(477):359-378. (Winkler interval score
   and Gaussian Continuous Ranked Probability Score.)
4. Van Loan CF. Computing integrals involving the matrix exponential. IEEE
   Trans Automat Control. 1978;23(3):395-404.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats
from scipy.linalg import expm

__all__ = [
    "KOVATCHEV_ALPHA",
    "KOVATCHEV_BETA",
    "KOVATCHEV_GAMMA",
    "KOVATCHEV_ZERO_RISK_MGDL",
    "kovatchev_symmetrize",
    "kovatchev_point_risk",
    "glycemic_risk_indices",
    "glycemic_risk_rmse",
    "trapezoidal_time_in_bands",
    "bartlett_effective_sample_size",
    "winkler_interval_score",
    "gaussian_crps",
    "exact_foh_first_order_filter",
    "van_loan_discretize_lti",
    "project_ar2_schur_stable",
    "ar2_wold_forecast_std",
]

# Exact Kovatchev (1997) symmetrization parameters mapping [20, 600] mg/dL onto
# a clinically symmetric risk manifold with zero-point ~112.5088 mg/dL.
KOVATCHEV_ALPHA: float = 1.084
KOVATCHEV_BETA: float = 5.381
KOVATCHEV_GAMMA: float = 1.509
KOVATCHEV_ZERO_RISK_MGDL: float = float(np.exp(KOVATCHEV_BETA ** (1.0 / KOVATCHEV_ALPHA)))


def kovatchev_symmetrize(glucose_mgdl: ArrayLike) -> np.ndarray:
    """Apply Kovatchev's nonlinear logarithmic symmetrization :math:`f(G)`.

    .. math::
        f(G) = \\gamma \\left( (\\ln G)^\\alpha - \\beta \\right)

    Inputs must be finite and strictly positive; values are evaluated on the
    physiological support ``[20, 600]`` mg/dL after positivity validation.
    """
    g = np.asarray(glucose_mgdl, dtype=np.float64)
    if not np.all(np.isfinite(g)) or np.any(g <= 0.0):
        raise ValueError("kovatchev_symmetrize requires strictly positive finite glucose values in mg/dL.")
    g_clamped = np.clip(g, 20.0, 600.0)
    return KOVATCHEV_GAMMA * (np.power(np.log(g_clamped), KOVATCHEV_ALPHA) - KOVATCHEV_BETA)


def kovatchev_point_risk(glucose_mgdl: ArrayLike) -> np.ndarray:
    """Quadratic clinical risk :math:`r(G) = 10 f(G)^2` on ``[0, 100+]``."""
    f_val = kovatchev_symmetrize(glucose_mgdl)
    return 10.0 * np.square(f_val)


def glycemic_risk_indices(glucose_mgdl: ArrayLike) -> Dict[str, float]:
    """Compute Low/High/Total Blood Glucose Risk Indices (LBGI, HBGI, BGRI).

    Decomposes :math:`r(G) = 10 f(G)^2` into its hypoglycemic branch
    (:math:`f(G) < 0`) and hyperglycemic branch (:math:`f(G) > 0`).
    """
    g = np.asarray(glucose_mgdl, dtype=np.float64).ravel()
    valid = g[np.isfinite(g) & (g > 0.0)]
    if valid.size == 0:
        raise ValueError("glycemic_risk_indices requires at least one valid positive glucose reading.")
    f_val = kovatchev_symmetrize(valid)
    r_low = 10.0 * np.square(np.minimum(0.0, f_val))
    r_high = 10.0 * np.square(np.maximum(0.0, f_val))
    lbgi = float(np.mean(r_low))
    hbgi = float(np.mean(r_high))
    return {
        "lbgi": lbgi,
        "hbgi": hbgi,
        "bgri": lbgi + hbgi,
    }


def glycemic_risk_rmse(y_true_mgdl: ArrayLike, y_pred_mgdl: ArrayLike) -> float:
    """Asymmetric Riemannian forecast error :math:`\\sqrt{\\mathbb{E}[(f(y) - f(\\hat{y}))^2]}`.

    Because :math:`|f'(G)| \\propto 1/G`, errors in or near hypoglycemia carry
    substantially higher metric weight than numerically identical errors in
    hyperglycemia.
    """
    yt = np.asarray(y_true_mgdl, dtype=np.float64).ravel()
    yp = np.asarray(y_pred_mgdl, dtype=np.float64).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("glycemic_risk_rmse requires non-empty matching y_true and y_pred arrays.")
    diff_f = kovatchev_symmetrize(yp) - kovatchev_symmetrize(yt)
    return float(np.sqrt(np.mean(np.square(diff_f))))


def trapezoidal_time_in_bands(
    time_minutes: ArrayLike,
    glucose_mgdl: ArrayLike,
    *,
    max_gap_minutes: float = 20.0,
) -> Dict[str, float]:
    """Exact continuous-time Time-in-Range (%) via piecewise-linear root integration.

    Unlike sample-counting estimators that bias unevenly sampled or gappy CGM
    streams, this integrates :math:`G(t)` linearly across each valid interval
    :math:`[t_k, t_{k+1}]` with :math:`0 < \\Delta t_k \\le \\Delta t_{\\max}` and
    computes exact analytic threshold-crossing durations for consensus bands:
    ``<54``, ``[54, 70)``, ``[70, 180]``, ``(180, 250]``, and ``>250`` mg/dL.
    """
    t = np.asarray(time_minutes, dtype=np.float64).ravel()
    g = np.asarray(glucose_mgdl, dtype=np.float64).ravel()
    if t.shape != g.shape or t.size < 2:
        raise ValueError("trapezoidal_time_in_bands requires matching arrays of length >= 2.")

    valid = np.isfinite(t) & np.isfinite(g) & (g > 0.0)
    t, g = t[valid], g[valid]
    if t.size < 2:
        raise ValueError("At least two finite positive (time, glucose) observations are required.")

    order = np.argsort(t, kind="mergesort")
    t, g = t[order], g[order]

    dt = np.diff(t)
    g0 = g[:-1]
    g1 = g[1:]
    keep = (dt > 0.0) & (dt <= float(max_gap_minutes))
    if not np.any(keep):
        raise ValueError(f"No contiguous intervals <= max_gap_minutes ({max_gap_minutes}) available.")

    dt = dt[keep]
    g0 = g0[keep]
    g1 = g1[keep]
    total_minutes = float(np.sum(dt))

    bands: Tuple[Tuple[str, float, float], ...] = (
        ("vlow_lt_54_pct", -np.inf, 54.0),
        ("low_54_70_pct", 54.0, 70.0),
        ("tir_70_180_pct", 70.0, 180.0),
        ("high_180_250_pct", 180.0, 250.0),
        ("vhigh_gt_250_pct", 250.0, np.inf),
    )

    dg = g1 - g0
    flat = np.abs(dg) < 1e-12
    safe_dg = np.where(flat, 1.0, dg)

    result: Dict[str, float] = {"integrated_minutes": total_minutes}
    for key, lo, hi in bands:
        # For non-flat segments G(u) = g0 + u * dg on u in [0, 1]
        u_a = (lo - g0) / safe_dg
        u_b = (hi - g0) / safe_dg
        u_min = np.minimum(u_a, u_b)
        u_max = np.maximum(u_a, u_b)
        frac_sloped = np.maximum(0.0, np.minimum(1.0, u_max) - np.maximum(0.0, u_min))

        # Exact consensus boundary conventions on flat segments:
        if key == "vlow_lt_54_pct":
            in_flat = g0 < 54.0
        elif key == "low_54_70_pct":
            in_flat = (g0 >= 54.0) & (g0 < 70.0)
        elif key == "tir_70_180_pct":
            in_flat = (g0 >= 70.0) & (g0 <= 180.0)
        elif key == "high_180_250_pct":
            in_flat = (g0 > 180.0) & (g0 <= 250.0)
        else:
            in_flat = g0 > 250.0

        frac = np.where(flat, in_flat.astype(np.float64), frac_sloped)
        result[key] = float(100.0 * np.sum(dt * frac) / total_minutes)

    return result


def bartlett_effective_sample_size(series: ArrayLike, *, max_lag: int = 48) -> float:
    """Geyer (1992) initial positive & monotone sequence effective sample size.

    Quantifies the independent sample equivalent :math:`N_{\\text{eff}} \\in [1, N]`
    of autocorrelated 5-minute CGM forecast errors.
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n <= 1:
        return float(n)
    centered = x - float(np.mean(x))
    gamma0 = float(np.dot(centered, centered) / n)
    if gamma0 <= 1e-15:
        return float(n)

    limit = min(int(max_lag), n - 1)
    # Ensure odd upper lag so (2m, 2m+1) pairs cleanly
    if limit % 2 == 0:
        limit -= 1
    if limit < 1:
        return float(n)

    rhos = np.ones(limit + 1, dtype=np.float64)
    for k in range(1, limit + 1):
        rhos[k] = float(np.dot(centered[:-k], centered[k:]) / (n * gamma0))

    # Geyer paired autocovariance sequence Gamma_m = rho_{2m} + rho_{2m+1}
    gammas: list[float] = []
    for m in range(0, (limit + 1) // 2):
        g_m = rhos[2 * m] + rhos[2 * m + 1]
        if g_m <= 0.0:
            break
        if gammas and g_m > gammas[-1]:
            g_m = gammas[-1]  # monotone envelope
        gammas.append(g_m)

    if not gammas:
        return float(n)
    tau_int = max(1.0, -1.0 + 2.0 * float(np.sum(gammas)))
    return float(np.clip(n / tau_int, 1.0, float(n)))


def winkler_interval_score(
    y_true: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    alpha: float = 0.10,
) -> float:
    """Mean Winkler strictly proper interval score for :math:`(1 - \\alpha)` bounds.

    .. math::
        S_\\alpha(l, u; y) = (u - l)
        + \\frac{2}{\\alpha}(l - y)\\mathbf{1}_{y < l}
        + \\frac{2}{\\alpha}(y - u)\\mathbf{1}_{y > u}
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    if yt.shape != lo.shape or yt.shape != hi.shape or yt.size == 0:
        raise ValueError("y_true, lower, and upper must be non-empty arrays of identical shape.")
    if np.any(hi < lo):
        raise ValueError("upper bound must be >= lower bound everywhere.")

    width = hi - lo
    below = np.maximum(0.0, lo - yt)
    above = np.maximum(0.0, yt - hi)
    scores = width + (2.0 / alpha) * (below + above)
    return float(np.mean(scores))


def gaussian_crps(y_true: ArrayLike, mean: ArrayLike, std: ArrayLike) -> float:
    """Analytical Continuous Ranked Probability Score for Gaussian forecasts.

    Reduces continuously to exact MAE as ``std -> 0+``.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    mu = np.asarray(mean, dtype=np.float64).ravel()
    sd = np.asarray(std, dtype=np.float64).ravel()
    if yt.shape != mu.shape or yt.shape != sd.shape or yt.size == 0:
        raise ValueError("y_true, mean, and std must have identical non-empty shape.")
    if np.any(sd < 0.0) or not (np.all(np.isfinite(yt)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(sd))):
        raise ValueError("gaussian_crps requires finite inputs and non-negative std.")

    safe_sd = np.where(sd > 1e-12, sd, 1.0)
    z = (yt - mu) / safe_sd
    crps_pos = safe_sd * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    crps = np.where(sd > 1e-12, crps_pos, np.abs(yt - mu))
    return float(np.mean(crps))


def exact_foh_first_order_filter(
    u: ArrayLike,
    dt: float,
    tau: float,
    *,
    y0: float | None = None,
) -> np.ndarray:
    """Exact First-Order Hold (FOH) solution of :math:`\\tau \\dot{y} + y = u(t)`.

    Integrates the continuous variation-of-constants integral assuming piecewise
    linear forcing :math:`u(t)` over each interval :math:`[t_{k-1}, t_k]`,
    achieving **zero steady-state phase lag bias** on linear glucose ramps.
    """
    arr = np.asarray(u, dtype=np.float64).ravel()
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if dt <= 0.0 or not np.isfinite(dt):
        raise ValueError("dt must be finite and strictly positive.")
    if tau <= 0.0:
        return arr.copy()

    h = float(dt) / float(tau)
    e = float(np.exp(-h))
    if h < 1e-5:
        # Taylor expansion of (1 - exp(-h)) / h avoiding 0/0 cancellation
        phi1 = 1.0 - 0.5 * h + (h * h) / 6.0 - (h * h * h) / 24.0
    else:
        phi1 = float(-np.expm1(-h) / h)

    b_curr = 1.0 - phi1
    b_prev = phi1 - e

    out = np.empty_like(arr)
    out[0] = float(arr[0]) if y0 is None else float(y0)
    for k in range(1, arr.size):
        out[k] = e * out[k - 1] + b_curr * arr[k] + b_prev * arr[k - 1]
    return out


def van_loan_discretize_lti(
    F: ArrayLike,
    Q_c: ArrayLike,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact discrete transition :math:`A_d` and covariance :math:`Q_d` via Van Loan (1978).

    Computes :math:`A_d = e^{F \\Delta t}` and
    :math:`Q_d = \\int_0^{\\Delta t} e^{F s} Q_c e^{F^\\top s} \\, ds` simultaneously
    via a :math:`2n \\times 2n` matrix exponential without Euler truncation error.
    """
    f_mat = np.asarray(F, dtype=np.float64)
    q_mat = np.asarray(Q_c, dtype=np.float64)
    if f_mat.ndim != 2 or f_mat.shape[0] != f_mat.shape[1] or q_mat.shape != f_mat.shape:
        raise ValueError("F and Q_c must be matching square 2-D matrices.")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and strictly positive.")

    n = f_mat.shape[0]
    q_sym = 0.5 * (q_mat + q_mat.T)
    block = np.zeros((2 * n, 2 * n), dtype=np.float64)
    block[:n, :n] = -f_mat * float(dt)
    block[:n, n:] = q_sym * float(dt)
    block[n:, n:] = f_mat.T * float(dt)

    exp_block = expm(block)
    f22 = exp_block[n:, n:]
    g12 = exp_block[:n, n:]
    a_d = f22.T.copy()
    q_d = a_d @ g12
    q_d = 0.5 * (q_d + q_d.T)
    return a_d, q_d


def project_ar2_schur_stable(
    reversion: float,
    momentum: float,
    *,
    margin: float = 1e-3,
) -> Tuple[float, float]:
    """Project difference-reversion AR(2) parameters into the Jury-Schur triangle.

    For :math:`G_{t+1} - \\mu = (1 + r + m)(G_t - \\mu) - m(G_{t-1} - \\mu) + \\varepsilon_{t+1}`,
    characteristic polynomial :math:`z^2 - a_1 z - a_2 = 0` with
    :math:`a_1 = 1 + r + m` and :math:`a_2 = -m` has roots strictly inside the
    unit circle iff :math:`|a_2| < 1`, :math:`1 - a_1 - a_2 > 0`, and
    :math:`1 + a_1 - a_2 > 0`.
    """
    m = float(np.clip(momentum, -1.0 + margin, 1.0 - margin))
    r_max = -margin
    r_min = -2.0 * (1.0 + m) + margin
    r = float(np.clip(reversion, min(r_min, r_max), r_max))
    return r, m


def ar2_wold_forecast_std(
    reversion: float,
    momentum: float,
    innov_sd: float,
    max_steps: int,
) -> np.ndarray:
    """Exact :math:`k`-step forecast error SD for difference-reversion AR(2).

    Evaluates exact Wold moving-average impulse responses
    :math:`\\psi_0 = 1, \\psi_1 = a_1, \\psi_j = a_1 \\psi_{j-1} + a_2 \\psi_{j-2}`
    and returns :math:`\\sigma_k = \\sigma_\\varepsilon \\sqrt{\\sum_{j=0}^{k-1} \\psi_j^2}`
    for :math:`k = 1, \\dots, \\text{max\\_steps}`.
    """
    steps = max(1, int(max_steps))
    r, m = project_ar2_schur_stable(reversion, momentum)
    a1 = 1.0 + r + m
    a2 = -m

    psi = np.empty(steps, dtype=np.float64)
    psi[0] = 1.0
    if steps >= 2:
        psi[1] = a1
    for j in range(2, steps):
        psi[j] = a1 * psi[j - 1] + a2 * psi[j - 2]

    cum_var = np.cumsum(np.square(psi))
    return float(max(0.0, innov_sd)) * np.sqrt(cum_var)
