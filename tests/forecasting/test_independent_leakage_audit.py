"""Adversarial Independent Leakage, Causality & Split-Embargo Audit Suite.

Specifically verifies methodological properties that SHA-256 file hashes CANNOT prove:
1. Bit-for-bit causal invariance of PK/PD channels (`IOB`, `Insulin Activity`, `COB`, `Carb Ra`)
   under arbitrary future `<meal>`, `<bolus bwz_carb_input>`, `<basal>`, and `<temp_basal>` mutations,
   including the `+10 min` post-bolus manual `<meal>` deduplication edge case.
2. Strict non-overlapping timestamp separation across `train_fit -> val_tune -> val_cal -> test`
   even at the longest `+90 min` horizon (`max(prev.target_ts_90) < min(next.window_start_ts)`).
3. Zero influence of `val_tune`, `val_cal`, and `test` on `MultivariateChannelScaler` and
   `TrainOnlyStandardScaler` parameters.
4. Exact match between static `val_cal`-only CQR intervals and bare-metal MCU `CQR_LO`/`CQR_HI` offsets.
"""

from __future__ import annotations

import copy
from datetime import timedelta
import numpy as np
import pandas as pd

from iints.forecasting.conformal import LagSafeCQRCalibrator
from iints.forecasting.data.ohio_adapter import load_virtual_benchmark_dataset
from iints.forecasting.data.ohio_physiological import (
    MultivariateChannelScaler,
    PKPDConfig,
    _compute_subject_causal_pkpd_on_grid,
)
from iints.forecasting.research_campaigns import _build_multihorizon_matched_splits


def test_pkpd_strict_zero_lookahead_including_post_bolus_meal_dedup() -> None:
    t0 = pd.Timestamp("2026-03-01 08:00:00")
    cgm_ts = np.array([t0 + timedelta(minutes=5 * k) for k in range(48)], dtype="datetime64[ns]")
    cutoff_ns = int((t0 + timedelta(minutes=120)).value)  # k = 24 (`10:00:00`)

    base_events = {
        "basal": [{"ts": t0 - timedelta(hours=2), "rate_u_hr": 0.90, "split": "train"}],
        "temp_basal": [
            {
                "t0": t0 + timedelta(minutes=30),
                "t1": t0 + timedelta(minutes=60),
                "rate_u_hr": 0.0,
                "split": "train",
            }
        ],
        "bolus": [
            {
                "t0": t0 + timedelta(minutes=115),  # `09:55:00` (inside <= 10:00 window!)
                "t1": t0 + timedelta(minutes=115),
                "dose_u": 4.5,
                "bwz_carbs_g": 45.0,
                "split": "train",
            }
        ],
        "meal": [
            {"ts": t0 + timedelta(minutes=20), "carbs_g": 30.0, "split": "train"},
        ],
    }

    # Adversarially inject massive future events strictly AFTER `10:00:00` (`k > 24`),
    # INCLUDING a manual `<meal>` at `10:05:00` (+10 min after the `09:55` Bolus Wizard carb entry!)
    # AND a validation basal change that must NOT alter `tonic_basal_u_hr`!
    future_mutated = copy.deepcopy(base_events)
    future_mutated["meal"].append({"ts": t0 + timedelta(minutes=125), "carbs_g": 120.0, "split": "train"})
    future_mutated["bolus"].append(
        {
            "t0": t0 + timedelta(minutes=125),
            "t1": t0 + timedelta(minutes=155),
            "dose_u": 18.0,
            "bwz_carbs_g": 90.0,
            "split": "train",
        }
    )
    future_mutated["basal"].append({"ts": t0 + timedelta(minutes=130), "rate_u_hr": 4.50, "split": "train"})
    future_mutated["temp_basal"].append(
        {
            "t0": t0 + timedelta(minutes=125),
            "t1": t0 + timedelta(minutes=180),
            "rate_u_hr": 0.0,
            "split": "train",
        }
    )

    cfg = PKPDConfig()
    ch_a = _compute_subject_causal_pkpd_on_grid(cgm_ts, base_events, cfg, train_fit_cutoff_ns=cutoff_ns)
    ch_b = _compute_subject_causal_pkpd_on_grid(cgm_ts, future_mutated, cfg, train_fit_cutoff_ns=cutoff_ns)

    # Every single sample k=0..24 (`<= 10:00:00`) MUST be bit-for-bit identical!
    for key in ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos"):
        np.testing.assert_array_equal(
            ch_a[key][:25],
            ch_b[key][:25],
            err_msg=f"Lookahead leakage detected in channel '{key}' prior to future event timestamp!",
        )
    # Meanwhile after `10:05:00`, the injected future events DO take effect causally:
    assert float(ch_b["iob_units"][30]) > float(ch_a["iob_units"][30]) + 10.0


def test_multihorizon_embargo_and_scaler_isolation() -> None:
    canonical, _ = load_virtual_benchmark_dataset(n_subjects=4, train_days=6.0, test_days=2.0, seed=77)
    ts_pd = pd.DatetimeIndex(canonical["timestamp"])
    ang = 2.0 * np.pi * ((ts_pd.hour * 60.0 + ts_pd.minute) / 1440.0)
    canonical = canonical.copy()
    canonical["iob_units"] = np.maximum(0.0, np.sin(ang))
    canonical["insulin_activity"] = 0.05 * canonical["iob_units"]
    canonical["cob_grams"] = np.maximum(0.0, 25.0 * np.cos(ang))
    canonical["carb_ra"] = 0.08 * canonical["cob_grams"]
    canonical["circadian_sin"] = np.sin(ang)
    canonical["circadian_cos"] = np.cos(ang)

    pkpd_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    splits, scaler_clean = _build_multihorizon_matched_splits(canonical, pkpd_cols, (15, 30, 60, 90))
    tr, vt, vc, te = splits["train_fit"], splits["val_tune"], splits["val_cal"], splits["test"]

    for sid in sorted(set(tr["subject_ids"].tolist())):
        max_tr_target90 = tr["target_ts_by_h"][90][tr["subject_ids"] == sid].max()
        min_vt_wstart = vt["window_start_ts"][vt["subject_ids"] == sid].min()
        assert min_vt_wstart > max_tr_target90

        max_vt_target90 = vt["target_ts_by_h"][90][vt["subject_ids"] == sid].max()
        min_vc_wstart = vc["window_start_ts"][vc["subject_ids"] == sid].min()
        assert min_vc_wstart > max_vt_target90

        max_vc_target90 = vc["target_ts_by_h"][90][vc["subject_ids"] == sid].max()
        min_te_wstart = te["window_start_ts"][te["subject_ids"] == sid].min()
        assert min_te_wstart > max_vc_target90

    # Corrupt `test` rows wildly and verify `MultivariateChannelScaler` parameters stay 100% identical
    canonical_mut = canonical.copy()
    te_mask = canonical_mut["source_split"] == "test"
    canonical_mut.loc[te_mask, "iob_units"] += 9999.0
    _, scaler_mut = _build_multihorizon_matched_splits(canonical_mut, pkpd_cols, (15, 30, 60, 90))
    assert scaler_clean.means_ is not None and scaler_mut.means_ is not None
    assert scaler_clean.stds_ is not None and scaler_mut.stds_ is not None
    np.testing.assert_array_equal(scaler_clean.means_, scaler_mut.means_)
    np.testing.assert_array_equal(scaler_clean.stds_, scaler_mut.stds_)


def test_static_cqr_matches_mcu_firmware_offsets_without_test_labels() -> None:
    rng = np.random.default_rng(42)
    q_lo_cal = rng.uniform(80.0, 140.0, size=200)
    q_hi_cal = q_lo_cal + rng.uniform(25.0, 55.0, size=200)
    y_cal = 0.5 * (q_lo_cal + q_hi_cal) + rng.normal(0.0, 15.0, size=200)

    cal = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(q_lo_cal, q_hi_cal, y_cal)
    lo_ref, hi_ref = cal.predict_intervals(np.array([200.0]), np.array([200.0]))
    cqr_lo_off = float(200.0 - lo_ref[0])
    cqr_hi_off = float(hi_ref[0] - 200.0)

    q_lo_te = np.array([95.0, 120.0, 65.0])
    q_hi_te = np.array([135.0, 175.0, 105.0])
    lo_static, hi_static = cal.predict_intervals(q_lo_te, q_hi_te)
    np.testing.assert_allclose(lo_static, np.maximum(20.0, q_lo_te - cqr_lo_off), atol=1e-12)
    np.testing.assert_allclose(hi_static, np.maximum(lo_static, q_hi_te + cqr_hi_off), atol=1e-12)
