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
    "paired_segment_block_bootstrap",
    "classify_mece_equivalence_outcome",
    "segment_aware_xcorr_lag",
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


def paired_segment_block_bootstrap(
    err_candidate: Sequence[float] | np.ndarray,
    err_reference: Sequence[float] | np.ndarray,
    segment_ids: Sequence[int] | np.ndarray,
    *,
    eval_mask: Sequence[bool] | np.ndarray | None = None,
    block_len: int = 48,
    n_boot: int = 2000,
    confidence: float = 0.95,
    stat: str = "rmse",
    seed: int = 42,
) -> Dict[str, Any]:
    """Strictly segment-respecting paired Moving-Block Bootstrap (Künsch 1989; KU Leuven Protocol v1.1).

    Guarantees:
    - Zero cross-gap blocks (`cross_gap_blocks == 0`): candidate blocks are constructed strictly
      within contiguous CGM sensor segments (`segment_ids`).
    - Renewal-Reward segment weighting ``w_s = m_s / min(m_s, block_len)`` so every segment ``s``
      of length ``m_s`` has expected bootstrap representation equal to ``m_s / N``, including
      intact short segments ``1 <= m_s < block_len``.
    - When ``eval_mask`` is supplied for subgroup evaluation (e.g. rapid excursions or hypoglycemia),
      blocks are drawn on the full unfiltered timeline and ``eval_mask`` is applied *inside* each
      resampled draw so subgroup filtering never fabricates artificial adjacency across sensor gaps.
    """
    e_cand = np.asarray(err_candidate, dtype=np.float64).ravel()
    e_ref = np.asarray(err_reference, dtype=np.float64).ravel()
    seg = np.asarray(segment_ids).ravel()
    if not (len(e_cand) == len(e_ref) == len(seg)) or len(e_cand) == 0:
        raise ValueError("err_candidate, err_reference, and segment_ids must be non-empty arrays of identical length.")
    if not (np.all(np.isfinite(e_cand)) and np.all(np.isfinite(e_ref))):
        raise ValueError("paired_segment_block_bootstrap requires finite error arrays.")
    if int(block_len) < 1:
        raise ValueError("block_len must be >= 1.")

    mask = np.ones(len(e_cand), dtype=bool) if eval_mask is None else np.asarray(eval_mask, dtype=bool).ravel()
    if len(mask) != len(e_cand) or int(np.sum(mask)) == 0:
        raise ValueError("eval_mask must match error length and select at least one valid window.")

    def _eval_contrast(a: np.ndarray, b: np.ndarray) -> float:
        if stat == "rmse":
            return float(np.sqrt(np.mean(a * a)) - np.sqrt(np.mean(b * b)))
        if stat == "mae":
            return float(np.mean(np.abs(a)) - np.mean(np.abs(b)))
        if stat == "mean":
            return float(np.mean(a) - np.mean(b))
        raise ValueError(f"Unsupported stat '{stat}'. Choose 'rmse', 'mae', or 'mean'.")

    n_total = len(e_cand)
    b_len = int(block_len)
    breaks = np.concatenate([[0], np.where(seg[1:] != seg[:-1])[0] + 1, [n_total]])

    seg_pools: List[List[np.ndarray]] = []
    seg_lengths: List[int] = []
    for b0, b1 in zip(breaks[:-1], breaks[1:]):
        m_s = int(b1 - b0)
        if m_s <= 0:
            continue
        seg_lengths.append(m_s)
        if m_s >= b_len:
            blocks_s = [np.arange(s, s + b_len, dtype=np.int64) for s in range(b0, b1 - b_len + 1)]
        else:
            blocks_s = [np.arange(b0, b1, dtype=np.int64)]
        seg_pools.append(blocks_s)

    seg_weights = np.array([m_s / float(min(m_s, b_len)) for m_s in seg_lengths], dtype=np.float64)
    seg_probs = seg_weights / np.sum(seg_weights)

    flat_blocks: List[np.ndarray] = []
    flat_probs_list: List[float] = []
    for s_prob, pool in zip(seg_probs, seg_pools):
        inv_k = float(s_prob) / float(len(pool))
        for blk in pool:
            flat_blocks.append(blk)
            flat_probs_list.append(inv_k)
    flat_probs = np.asarray(flat_probs_list, dtype=np.float64)
    flat_probs /= np.sum(flat_probs)

    point_diff = _eval_contrast(e_cand[mask], e_ref[mask])
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(int(n_boot), dtype=np.float64)
    n_pool = len(flat_blocks)
    cross_gap_blocks = 0

    for bi in range(int(n_boot)):
        for _attempt in range(250):
            collected: List[np.ndarray] = []
            cur_len = 0
            while cur_len < n_total:
                b_idx = int(rng.choice(n_pool, p=flat_probs))
                blk = flat_blocks[b_idx]
                if cur_len + len(blk) > n_total:
                    blk = blk[: n_total - cur_len]
                if len(blk) > 1 and np.any(seg[blk[1:]] != seg[blk[:-1]]):
                    cross_gap_blocks += 1
                collected.append(blk)
                cur_len += len(blk)
            idx = np.concatenate(collected)
            sub_idx = idx[mask[idx]]
            if len(sub_idx) > 0:
                boot_diffs[bi] = _eval_contrast(e_cand[sub_idx], e_ref[sub_idx])
                break
        else:
            raise RuntimeError("eval_mask too sparse to generate non-empty segment-block bootstrap draw.")

    if cross_gap_blocks != 0:
        raise AssertionError(f"Segment boundary violated in Moving-Block Bootstrap ({cross_gap_blocks} cross-gap blocks).")

    alpha = 1.0 - float(confidence)
    ci_lo, ci_hi = np.quantile(boot_diffs, [0.5 * alpha, 1.0 - 0.5 * alpha])
    p_two = min(1.0, float(2.0 * min(np.mean(boot_diffs >= 0.0), np.mean(boot_diffs <= 0.0))))
    return {
        "stat": stat,
        "n_windows_total": int(n_total),
        "n_windows_evaluated": int(np.sum(mask)),
        "n_segments": int(len(seg_lengths)),
        "n_intrasegment_blocks": int(n_pool),
        "cross_gap_blocks": 0,
        "block_len": b_len,
        "point_diff": float(point_diff),
        "ci_low": float(ci_lo),
        "ci_high": float(ci_hi),
        "p_two_sided": float(p_two),
    }


def classify_mece_equivalence_outcome(
    point_diff: float,
    ci_low: float,
    ci_high: float,
    *,
    margin_delta: float = 0.50,
) -> Dict[str, Any]:
    """6-category MECE superiority / equivalence / non-significance classifier (ICH-E9 / Protocol v1.1).

    For lower-is-better error contrasts ``Delta = Metric(candidate) - Metric(reference)`` around a
    pre-specified technical margin ``delta > 0``, strictly distinguishes practical equivalence
    (``B1``: entire CI inside ``[-delta, +delta]``) from an inconclusive non-significant result
    (``B2``: CI crosses ``0`` AND extends outside ``[-delta, +delta]`` — NEVER equating ``p > 0.05``
    with equivalence!).
    """
    d = float(point_diff)
    lo = float(ci_low)
    hi = float(ci_high)
    delta = float(margin_delta)
    if not (np.isfinite(d) and np.isfinite(lo) and np.isfinite(hi) and np.isfinite(delta)) or delta <= 0.0:
        raise ValueError("point_diff, ci_low, ci_high must be finite and margin_delta must be > 0.")
    if lo > d + 1e-9 or d > hi + 1e-9:
        raise ValueError(f"Invalid confidence interval ordering: expected ci_low <= point_diff <= ci_high, got [{lo}, {d}, {hi}].")

    if hi < 0.0:
        if d <= -delta:
            code, label = "A1", "superior_beyond_margin"
        else:
            code, label = "A2", "statistically_better_within_margin"
    elif lo > 0.0:
        if d >= delta:
            code, label = "C2", "inferior_beyond_margin"
        else:
            code, label = "C1", "statistically_worse_within_margin"
    else:
        if lo >= -delta and hi <= delta:
            code, label = "B1", "equivalent_within_margin"
        else:
            code, label = "B2", "inconclusive_non_significant"

    return {
        "category": code,
        "outcome": label,
        "point_diff": d,
        "ci_low": lo,
        "ci_high": hi,
        "margin_delta": delta,
        "is_equivalent": code == "B1",
        "is_superior": code in {"A1", "A2"},
        "is_inconclusive": code == "B2",
    }


def segment_aware_xcorr_lag(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    segment_ids: Sequence[int] | np.ndarray,
    *,
    step_minutes: float = 5.0,
    max_lag_steps: int = 15,
) -> Dict[str, float]:
    """Segment-respecting cross-correlation lag (min) on both glucose level ``G`` and ``Delta G``.

    Evaluates ``Corr(y_true(t), y_pred(t + k))`` for ``k in [-6 .. +max_lag_steps]`` strictly inside
    contiguous sensor segments (`0` cross-gap pairs), reporting lag on BOTH level ``G`` and first
    differences ``Delta G`` so level mean-reversion never masks phase delay.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    seg = np.asarray(segment_ids).ravel()
    if not (len(yt) == len(yp) == len(seg)) or len(yt) < 8:
        raise ValueError("y_true, y_pred, and segment_ids must have matching length >= 8.")

    shifts = np.arange(-6, max(2, int(max_lag_steps)) + 1, dtype=int)

    def _xcorr(use_diff: bool) -> tuple[float, float, float]:
        corrs = np.zeros(len(shifts), dtype=np.float64)
        for idx_s, s in enumerate(shifts):
            us: List[np.ndarray] = []
            vs: List[np.ndarray] = []
            for suid in np.unique(seg):
                m = seg == suid
                a = yt[m]
                b = yp[m]
                if use_diff:
                    if len(a) < 3:
                        continue
                    a = np.diff(a)
                    b = np.diff(b)
                if len(a) <= abs(int(s)) + 4:
                    continue
                if s > 0:
                    us.append(a[:-s])
                    vs.append(b[s:])
                elif s < 0:
                    us.append(a[-s:])
                    vs.append(b[:s])
                else:
                    us.append(a)
                    vs.append(b)
            if not us:
                continue
            u = np.concatenate(us)
            v = np.concatenate(vs)
            u = u - float(np.mean(u))
            v = v - float(np.mean(v))
            denom = float(np.linalg.norm(u) * np.linalg.norm(v))
            corrs[idx_s] = float(np.dot(u, v) / denom) if denom > 1e-10 else 0.0
        best_i = int(np.argmax(corrs))
        zero_i = int(np.where(shifts == 0)[0][0])
        return float(shifts[best_i] * float(step_minutes)), float(corrs[best_i]), float(corrs[zero_i])

    lag_lvl, peak_lvl, zero_lvl = _xcorr(use_diff=False)
    lag_d1, peak_d1, zero_d1 = _xcorr(use_diff=True)
    return {
        "level_lag_minutes": lag_lvl,
        "level_xcorr_at_lag": peak_lvl,
        "level_xcorr_at_zero": zero_lvl,
        "delta_lag_minutes": lag_d1,
        "delta_xcorr_at_lag": peak_d1,
        "delta_xcorr_at_zero": zero_d1,
    }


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
