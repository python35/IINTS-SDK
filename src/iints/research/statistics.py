"""D. Within-Patient Paired Statistical Analysis (Zero Pseudoreplication).

Fundamental statistical principle:
Thousands of 5-minute CGM samples from one virtual patient are NOT independent
observations. Every analysis here first aggregates per virtual patient ``i``,
computes within-patient paired differences against the pre-registered control
condition ``Delta_i = Metric_i(cond) - Metric_i(control)``, and then computes
patient-level bootstrap confidence intervals, Wilcoxon signed-rank tests, and
Holm-Bonferroni multiplicity-adjusted p-values across the virtual cohort.

Research, education and in-silico evaluation only; not a medical device.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence
from typing import cast

import numpy as np
import pandas as pd
from scipy import stats

from iints.research.designer import ResearchPlan

__all__ = [
    "holm_bonferroni",
    "benjamini_hochberg_fdr",
    "paired_bootstrap_ci",
    "bca_bootstrap_ci",
    "exact_paired_permutation_p",
    "hodges_lehmann_location",
    "matched_rank_biserial",
    "analyze_research_results",
]


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: (np.isnan(x[1]), x[1]))
    adjusted = [float("nan")] * m
    n_valid = sum(1 for _, pv in indexed if not np.isnan(pv))
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        if np.isnan(p_val):
            adjusted[orig_idx] = float("nan")
            continue
        scaled = min(1.0, float(p_val) * max(1, n_valid - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> List[float]:
    """Step-up Benjamini-Hochberg False Discovery Rate (FDR) q-values."""
    m = len(p_values)
    if m == 0:
        return []
    valid_pairs = [(idx, float(p)) for idx, p in enumerate(p_values) if not np.isnan(p)]
    adjusted = [float("nan")] * m
    n_valid = len(valid_pairs)
    if n_valid == 0:
        return adjusted
    valid_pairs.sort(key=lambda item: item[1])
    running_min = 1.0
    for rev_rank in range(n_valid - 1, -1, -1):
        orig_idx, p_val = valid_pairs[rev_rank]
        q_val = min(1.0, p_val * n_valid / float(rev_rank + 1))
        running_min = min(running_min, q_val)
        adjusted[orig_idx] = running_min
    return adjusted


def paired_bootstrap_ci(
    values: np.ndarray,
    *,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric patient-level percentile bootstrap CI for the mean."""
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return float("nan"), float("nan")
    if clean.size == 1:
        return float(clean[0]), float(clean[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, clean.size, size=(n_boot, clean.size))
    means = np.mean(clean[idx], axis=1)
    alpha = 0.5 * (1.0 - confidence)
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def bca_bootstrap_ci(
    values: np.ndarray,
    *,
    confidence: float = 0.95,
    n_boot: int = 4000,
    seed: int = 42,
) -> tuple[float, float]:
    """Efron's Bias-Corrected and Accelerated (BCa) second-order bootstrap CI.

    Achieves :math:`O(n^{-1})` coverage accuracy on skewed small-sample cohorts
    (such as :math:`N = 12` T1D participants) via jackknife acceleration
    :math:`\\hat{a}` and median-bias correction :math:`\\hat{z}_0`. Falls back
    cleanly to percentile quantiles when all observations are identical.
    """
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    n = int(clean.size)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1 or float(np.ptp(clean)) <= 1e-14:
        return float(clean[0]), float(clean[0])

    theta_hat = float(np.mean(clean))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(clean[idx], axis=1)

    # Bias-correction factor z0 (clamped strictly inside (0, 1) to avoid +/-inf)
    prop_less = float(np.mean(boot_means < theta_hat))
    prop_clamped = float(np.clip(prop_less, 0.5 / n_boot, 1.0 - 0.5 / n_boot))
    z0 = float(stats.norm.ppf(prop_clamped))

    # Exact O(n) leave-one-out jackknife means for acceleration a_hat
    total = float(np.sum(clean))
    jack_means = (total - clean) / float(n - 1)
    jack_diff = float(np.mean(jack_means)) - jack_means
    denom = 6.0 * float(np.sum(jack_diff ** 2) ** 1.5)
    a_hat = float(np.sum(jack_diff ** 3) / denom) if denom > 1e-18 else 0.0

    alpha = 0.5 * (1.0 - confidence)
    z_lo = float(stats.norm.ppf(alpha))
    z_hi = float(stats.norm.ppf(1.0 - alpha))

    def _adj_q(z_alpha: float) -> float:
        num = z0 + z_alpha
        den = 1.0 - a_hat * num
        if abs(den) <= 1e-9:
            return float(stats.norm.cdf(z_alpha))
        return float(np.clip(stats.norm.cdf(z0 + num / den), 0.0, 1.0))

    q_lo, q_hi = _adj_q(z_lo), _adj_q(z_hi)
    return float(np.quantile(boot_means, min(q_lo, q_hi))), float(np.quantile(boot_means, max(q_lo, q_hi)))


def exact_paired_permutation_p(
    deltas: np.ndarray,
    *,
    max_exact_n: int = 20,
    n_mc: int = 10_000,
    seed: int = 42,
) -> float:
    """Exact two-sided Fisher sign-flip permutation p-value for paired differences.

    For :math:`1 \\le N \\le \\text{max\\_exact\\_n}` (e.g. :math:`N = 12` subjects,
    :math:`2^{12} = 4096` sign configurations), enumerates **all** :math:`2^N`
    hypercube sign flips exactly with zero rank loss or normal approximation.
    For larger :math:`N`, uses the unbiased Phipson-Smyth Monte Carlo estimator.
    """
    clean = np.asarray(deltas, dtype=float)
    clean = clean[np.isfinite(clean)]
    n = int(clean.size)
    if n == 0:
        return float("nan")
    obs_abs = abs(float(np.sum(clean)))
    if obs_abs <= 1e-15:
        return 1.0

    if n <= int(max_exact_n):
        bits = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1)
        signs = 2.0 * bits.astype(np.float64) - 1.0
        perm_abs_sums = np.abs(signs @ clean)
        return float(np.mean(perm_abs_sums >= obs_abs - 1e-12))

    rng = np.random.default_rng(seed)
    signs_mc = rng.choice((-1.0, 1.0), size=(int(n_mc), n))
    perm_abs_sums = np.abs(signs_mc @ clean)
    exceed = int(np.sum(perm_abs_sums >= obs_abs - 1e-12))
    return float((exceed + 1) / (int(n_mc) + 1))


def hodges_lehmann_location(deltas: np.ndarray) -> float:
    """Exact Hodges-Lehmann pseudomedian :math:`\\text{median}_{1 \\le i \\le j \\le n} \\frac{\\Delta_i + \\Delta_j}{2}`.

    The location estimator mathematically dual to the Wilcoxon signed-rank test.
    """
    clean = np.asarray(deltas, dtype=float)
    clean = clean[np.isfinite(clean)]
    n = int(clean.size)
    if n == 0:
        return float("nan")
    iu, ju = np.triu_indices(n)
    walsh = 0.5 * (clean[iu] + clean[ju])
    return float(np.median(walsh))


def matched_rank_biserial(deltas: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation :math:`r_{\\text{rb}} \\in [-1, 1]`.

    Defined as :math:`(W^+ - W^-) / (n_{\\text{nz}}(n_{\\text{nz}} + 1) / 2)` on
    non-zero paired differences; negative values mean Candidate < Reference.
    """
    clean = np.asarray(deltas, dtype=float)
    clean = clean[np.isfinite(clean)]
    nz = clean[np.abs(clean) > 1e-12]
    n_nz = int(nz.size)
    if n_nz == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz), method="average")
    w_pos = float(np.sum(ranks[nz > 0.0]))
    w_neg = float(np.sum(ranks[nz < 0.0]))
    total_rank = 0.5 * n_nz * (n_nz + 1)
    return float((w_pos - w_neg) / total_rank)


def _wilcoxon_p(deltas: np.ndarray) -> float:
    clean = deltas[np.isfinite(deltas)]
    nonzero = clean[np.abs(clean) > 1e-12]
    if nonzero.size < 5:
        return 1.0 if clean.size > 0 and np.all(np.abs(clean) <= 1e-12) else float("nan")
    try:
        res = stats.wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
        return float(res.pvalue)
    except Exception:
        return float("nan")


def analyze_research_results(
    cell_metrics: pd.DataFrame,
    plan: ResearchPlan,
) -> Dict[str, Any]:
    """Compute patient-level condition summaries, paired deltas, generalization & failure audits."""
    proto = plan.statistical_protocol
    horizon = int(proto.primary_horizon_minutes)
    metric = proto.primary_metric
    control_id = plan.control_condition_id

    h_df = cell_metrics[cell_metrics["horizon_min"] == horizon].copy()
    if h_df.empty:
        raise ValueError(f"No rows found for primary_horizon_minutes={horizon}")

    # 1. Aggregate across in-distribution scenarios per (profile_id, split, simulator_model, condition_id, algorithm_id)
    in_dist = h_df[h_df["regime"] == "in_distribution"]
    if in_dist.empty:
        in_dist = h_df

    patient_level = (
        in_dist.groupby(
            ["profile_id", "split", "simulator_model", "condition_id", "dropout_minutes", "algorithm_id"],
            as_index=False,
        )[
            ["mae", "rmse", "dropout_mae", "dropout_recovery_mae", "clarke_ab_pct", "coverage_90_pct"]
        ]
        .mean()
    )

    # 2. Condition summary per (condition_id, algorithm_id) across virtual patients
    cond_rows: List[Dict[str, Any]] = []
    for (cond_id, drop_min, algo_id), grp in patient_level.groupby(
        ["condition_id", "dropout_minutes", "algorithm_id"]
    ):
        vals = grp[metric].to_numpy(dtype=float)
        ci_lo, ci_hi = paired_bootstrap_ci(
            vals, confidence=proto.confidence_level, n_boot=proto.bootstrap_resamples, seed=plan.master_seed
        )
        cond_rows.append(
            {
                "condition_id": str(cond_id),
                "dropout_minutes": int(cast(Any, drop_min)),
                "algorithm_id": str(algo_id),
                "n_patients": int(len(grp)),
                "mean_mae": float(np.mean( grp["mae"])),
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "median_mae": float(np.median(vals)),
                "iqr_mae": float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25)),
                "p95_patient_mae": float(np.quantile(vals, 0.95)),
                "mean_rmse": float(np.mean(grp["rmse"])),
                "mean_dropout_mae": float(np.nanmean(grp["dropout_mae"])) if grp["dropout_mae"].notna().any() else float("nan"),
                "mean_recovery_mae": (
                    float(np.nanmean(grp["dropout_recovery_mae"]))
                    if grp["dropout_recovery_mae"].notna().any()
                    else float("nan")
                ),
                "mean_clarke_ab_pct": float(np.mean(grp["clarke_ab_pct"])),
                "mean_coverage_90_pct": float(np.mean(grp["coverage_90_pct"])),
            }
        )
    condition_summary = pd.DataFrame(cond_rows).sort_values(["dropout_minutes", "mean_mae"]).reset_index(drop=True)

    # 3. Within-patient paired differences vs control condition
    ctrl = patient_level[patient_level["condition_id"] == control_id][
        ["profile_id", "algorithm_id", metric, "rmse"]
    ].rename(columns={metric: "ctrl_metric", "rmse": "ctrl_rmse"})

    paired_rows: List[Dict[str, Any]] = []
    merged = patient_level[patient_level["condition_id"] != control_id].merge(
        ctrl, on=["profile_id", "algorithm_id"], how="inner"
    )
    for (cond_id, drop_min, algo_id), grp in merged.groupby(["condition_id", "dropout_minutes", "algorithm_id"]):
        deltas = (grp[metric] - grp["ctrl_metric"]).to_numpy(dtype=float)
        ci_lo, ci_hi = bca_bootstrap_ci(
            deltas, confidence=proto.confidence_level, n_boot=proto.bootstrap_resamples, seed=plan.master_seed
        )
        p_raw = _wilcoxon_p(deltas)
        p_perm = exact_paired_permutation_p(deltas, seed=plan.master_seed)
        paired_rows.append(
            {
                "condition_id": str(cond_id),
                "dropout_minutes": int(cast(Any, drop_min)),
                "algorithm_id": str(algo_id),
                "n_paired_patients": int(len(deltas)),
                "mean_delta_mae": float(np.mean(deltas)),
                "hodges_lehmann_delta": hodges_lehmann_location(deltas),
                "ci95_delta_low": ci_lo,
                "ci95_delta_high": ci_hi,
                "median_delta_mae": float(np.median(deltas)),
                "rank_biserial_r": matched_rank_biserial(deltas),
                "pct_patients_degraded": 100.0 * float(np.mean(deltas > 0.0)),
                "worst_patient_delta_mae": float(np.max(deltas)),
                "wilcoxon_p_raw": p_raw,
                "permutation_p_exact": p_perm,
            }
        )
    paired_summary = pd.DataFrame(paired_rows)
    if not paired_summary.empty:
        paired_summary["p_holm_bonferroni"] = holm_bonferroni(paired_summary["wilcoxon_p_raw"].tolist())
        paired_summary["q_benjamini_hochberg"] = benjamini_hochberg_fdr(paired_summary["permutation_p_exact"].tolist())
        paired_summary = paired_summary.sort_values(["dropout_minutes", "mean_delta_mae"]).reset_index(drop=True)

    # 4. Generalization on strictly held-out UNSEEN profiles vs DEV profiles
    split_summary = (
        patient_level.groupby(["split", "condition_id", "dropout_minutes", "algorithm_id"], as_index=False)[
            ["mae", "rmse", "dropout_mae"]
        ]
        .mean()
        .sort_values(["split", "dropout_minutes", "mae"])
        .reset_index(drop=True)
    )

    # 5. Generalization on OOD Adversarial Boundary Scenarios
    ood_df = h_df[h_df["regime"] == "ood_stress"]
    if not ood_df.empty:
        ood_summary = (
            ood_df.groupby(["scenario_id", "condition_id", "dropout_minutes", "algorithm_id"], as_index=False)[
                ["mae", "rmse", "dropout_mae", "dropout_recovery_mae"]
            ]
            .mean()
            .sort_values(["scenario_id", "dropout_minutes", "mae"])
            .reset_index(drop=True)
        )
    else:
        ood_summary = pd.DataFrame()

    # 6. Cross-simulator rank concordance (if >1 simulator backend present)
    simulators = sorted(patient_level["simulator_model"].unique())
    cross_sim_summary = pd.DataFrame()
    if len(simulators) > 1:
        cross_sim_summary = (
            patient_level.groupby(["simulator_model", "condition_id", "algorithm_id"], as_index=False)[
                ["mae", "rmse", "dropout_mae"]
            ]
            .mean()
            .sort_values(["simulator_model", "condition_id", "mae"])
            .reset_index(drop=True)
        )

    # 7. Worst-case failure audit (top 10 worst individual cells)
    worst_cases = (
        h_df.sort_values("mae", ascending=False)
        .head(10)[
            [
                "profile_id",
                "split",
                "scenario_id",
                "regime",
                "condition_id",
                "algorithm_id",
                "mae",
                "rmse",
                "dropout_mae",
            ]
        ]
        .reset_index(drop=True)
    )

    return {
        "primary_horizon_minutes": horizon,
        "primary_metric": metric,
        "control_condition_id": control_id,
        "patient_level": patient_level,
        "condition_summary": condition_summary,
        "paired_vs_control": paired_summary,
        "split_generalization": split_summary,
        "ood_boundary_summary": ood_summary,
        "cross_simulator_summary": cross_sim_summary,
        "worst_cases": worst_cases,
    }
