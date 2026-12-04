"""Unit & Causality Tests for Official AZT1D External Validation Adapter (`azt1d_adapter.py`)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from iints.forecasting.data.azt1d_adapter import (
    _compute_azt1d_causal_pkpd_on_grid,
    discover_canonical_azt1d_csvs,
    extract_azt1d_multihorizon_eval_bundle,
    load_azt1d_multivariate_dataset,
)
from iints.forecasting.data.ohio_physiological import PKPDConfig


def test_azt1d_adapter_handles_subject14_column_ocr_basal_and_duplicate_hygiene(tmp_path: Path) -> None:
    cgm_root = tmp_path / "AZT1D 2025" / "CGM Records"
    vis_root = tmp_path / "AZT1D 2025" / "Visual Statistics" / "Subject 1"
    s1_dir = cgm_root / "Subject 1"
    s14_dir = cgm_root / "Subject 14"
    s1_dir.mkdir(parents=True)
    s14_dir.mkdir(parents=True)
    vis_root.mkdir(parents=True)

    # Scratch file inside Visual Statistics MUST be ignored
    (vis_root / "Merged Subject 1.csv").write_text("EventDateTime,CGM\n2024-01-01 00:00:00,999\n", encoding="utf-8")

    t0 = pd.Timestamp("2024-01-10 00:00:00")
    rows_s1 = []
    rows_s14 = []
    for k in range(60):
        ts_str = (t0 + timedelta(minutes=5 * k)).strftime("%Y-%m-%d %H:%M:%S")
        # Inject OCR decimal-drop `900.0` at k=10 in Subject 1
        basal_val = 900.0 if k == 10 else 0.85
        bolus_val = 3.5 if k == 8 else np.nan
        carb_val = 40.0 if k == 8 else np.nan
        rows_s1.append(
            {
                "EventDateTime": ts_str,
                "DeviceMode": "sleep" if k < 20 else np.nan,
                "BolusType": "Standard" if k == 8 else np.nan,
                "Basal": basal_val,
                "CorrectionDelivered": 0.0 if k == 8 else np.nan,
                "TotalBolusInsulinDelivered": bolus_val,
                "FoodDelivered": bolus_val,
                "CarbSize": carb_val,
                "CGM": 115 + (k % 9),
            }
        )
        # Exact merge duplicate at k=8 must NOT double the 3.5 U bolus!
        if k == 8:
            rows_s1.append(rows_s1[-1].copy())

        rows_s14.append(
            {
                "EventDateTime": ts_str,
                "Basal": 0.65,
                "BolusType": np.nan,
                "CarbSize": np.nan,
                "CorrectionDelivered": np.nan,
                "FoodDelivered": np.nan,
                "Readings (CGM / BGM)": 130 + (k % 7),
                "TotalBolusInsulinDelivered": np.nan,
                "DeviceMode": np.nan,
            }
        )

    # Inject a conflicting duplicate timestamp at k=50 in Subject 14 (`130` vs `195`)
    bad_dup = rows_s14[50].copy()
    bad_dup["Readings (CGM / BGM)"] = 195
    rows_s14.append(bad_dup)

    pd.DataFrame(rows_s1).to_csv(s1_dir / "Subject 1.csv", index=False)
    pd.DataFrame(rows_s14).to_csv(s14_dir / "Subject 14.csv", index=False)

    found = discover_canonical_azt1d_csvs(tmp_path)
    assert len(found) == 2

    df, qual, mod_reps = load_azt1d_multivariate_dataset(tmp_path)
    assert qual.is_synthetic is False
    assert qual.dataset_id == "azt1d_2025"
    assert set(df["subject_id"].unique()) == {"AZ01", "AZ14"}
    assert set(df["source_split"].unique()) == {"test"}

    r1 = [r for r in mod_reps if r.subject_id == "AZ01"][0]
    r14 = [r for r in mod_reps if r.subject_id == "AZ14"][0]
    assert r1.basal_ocr_out_of_bounds_rows == 1
    assert r1.exact_duplicate_rows_dropped == 1
    assert abs(r1.total_bolus_units - 3.5) < 1e-6  # Not doubled to 7.0!
    assert r14.cgm_column_name == "Readings (CGM / BGM)"
    assert r14.conflicting_timestamp_rows == 1

    # Verify frozen OhioT1DM scaler application does not fit on AZT1D
    bundle = extract_azt1d_multihorizon_eval_bundle(
        df,
        frozen_ohio_exo_mean=[2.4, 0.1, 10.0, 0.6, 0.0, 0.0],
        frozen_ohio_exo_std=[3.7, 0.15, 19.2, 1.04, 0.7, 0.7],
    )
    assert bundle["X"].shape[1:] == (12, 7)
    assert bundle["Y"].shape[1] == 4


def test_azt1d_pkpd_strict_zero_lookahead_with_hourly_basal_lag() -> None:
    t0 = np.datetime64("2024-02-01T00:00:00", "ns")
    cgm_ts = t0 + np.arange(48) * np.timedelta64(5, "m")

    b_ts_a = cgm_ts[:24]
    b_rate_a = np.full(24, 0.80)
    bol_ts_a = np.array([cgm_ts[10]], dtype="datetime64[ns]")
    bol_u_a = np.array([2.5])
    carb_ts_a = np.array([cgm_ts[10]], dtype="datetime64[ns]")
    carbs_g_a = np.array([35.0])

    # Mutate basal, bolus, and carbs at k >= 24 (`t >= 120 min`) and verify k=0..23 (`<= 115 min`) are bit-identical!
    b_ts_b = cgm_ts.copy()
    b_rate_b = np.concatenate([np.full(24, 0.80), np.full(24, 9.50)])
    bol_ts_b = np.array([cgm_ts[10], cgm_ts[24]], dtype="datetime64[ns]")
    bol_u_b = np.array([2.5, 22.0])
    carb_ts_b = np.array([cgm_ts[10], cgm_ts[24]], dtype="datetime64[ns]")
    carbs_g_b = np.array([35.0, 180.0])

    cfg = PKPDConfig()
    out_a = _compute_azt1d_causal_pkpd_on_grid(cgm_ts, b_ts_a, b_rate_a, bol_ts_a, bol_u_a, carb_ts_a, carbs_g_a, cfg)
    out_b = _compute_azt1d_causal_pkpd_on_grid(cgm_ts, b_ts_b, b_rate_b, bol_ts_b, bol_u_b, carb_ts_b, carbs_g_b, cfg)

    for ch in ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos"):
        np.testing.assert_array_equal(out_a[ch][:24], out_b[ch][:24])
    # And because hourly basal at k=24 (`t=120m`) is lagged by +60m (`t=180m` -> k=36), even k=24..35 basal stays unperturbed!
    assert float(out_b["iob_units"][38]) > float(out_a["iob_units"][38]) + 5.0
