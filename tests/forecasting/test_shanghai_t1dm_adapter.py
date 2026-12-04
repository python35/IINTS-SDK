"""Causality, zero-lookahead, and clinical unit parsing tests for `shanghai_t1dm_adapter`."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from iints.forecasting.data.shanghai_t1dm_adapter import (
    extract_shanghai_t1dm_multihorizon_eval_bundle,
    load_shanghai_t1dm_multivariate_dataset,
    parse_shanghai_dietary_carbs_grams,
    parse_shanghai_sc_insulin_entry,
)


def test_shanghai_sc_insulin_and_weighed_dietary_parsers() -> None:
    # Combined rapid + long-acting basal with non-breaking space
    bol1, bas1 = parse_shanghai_sc_insulin_entry("Humulin R, 2 IU, insulin\xa0degludec, 12 IU")
    assert np.isclose(bol1, 2.0)
    assert len(bas1) == 1 and np.isclose(bas1[0][0], 0.5) and np.isclose(bas1[0][1], 24.0)

    # Premixed Novolin 30R (30% bolus, 70% NPH over 12h)
    bol2, bas2 = parse_shanghai_sc_insulin_entry("Novolin 30R, 12 IU")
    assert np.isclose(bol2, 3.6)
    assert len(bas2) == 1 and np.isclose(bas2[0][0], 8.4 / 12.0) and np.isclose(bas2[0][1], 12.0)

    # Semicolon-separated detemir + Novolin R
    bol3, bas3 = parse_shanghai_sc_insulin_entry("insulin detemir, 6 IU; Novolin R, 4 IU")
    assert np.isclose(bol3, 4.0)
    assert len(bas3) == 1 and np.isclose(bas3[0][0], 0.25)

    # Hospital weighed meals & hypoglycemia rescue sugar pills
    assert parse_shanghai_dietary_carbs_grams("data not available") == 0.0
    assert np.isclose(parse_shanghai_dietary_carbs_grams("2 sugar pills (equal to 30 g glucose)"), 30.0)
    cho_meal = parse_shanghai_dietary_carbs_grams(
        "Egg 64 g\nCoarse grain steamed bread 130 g\nBoiled vegetable 100 g"
    )
    assert np.isclose(cho_meal, 0.64 + 58.5 + 3.0)


def test_shanghai_zero_lookahead_and_suspend_basal_handling(tmp_path: Path) -> None:
    sub_dir = tmp_path / "Shanghai_T1DM"
    sub_dir.mkdir(parents=True)

    # Build 20 native 15-min FreeStyle Libre rows (`5 hours`) starting at non-zero phase `:43`
    t0 = pd.Timestamp("2021-07-30 16:43:00")
    ts = [t0 + timedelta(minutes=15 * k) for k in range(20)]
    cgm_base = [120.0 + 3.0 * k for k in range(20)]
    basal: list[object] = [0.6] + [np.nan] * 19
    basal[4] = "temporarily suspend insulin delivery"
    basal[8] = 0.5
    bolus: list[object] = [np.nan] * 20
    bolus[2] = 4.0

    df_a = pd.DataFrame(
        {
            "Date": ts,
            "CGM (mg / dl)": cgm_base,
            "CBG (mg / dl)": [np.nan] * 20,
            "Dietary intake": [np.nan] * 20,
            "Insulin dose - s.c.": [np.nan] * 20,
            "CSII - bolus insulin (Novolin R, IU)": bolus,
            "CSII - basal insulin (Novolin R, IU / H)": basal,
            "Insulin dose - i.v.": [np.nan] * 20,
        }
    )
    p_a = sub_dir / "1001_0_20210730.xlsx"
    df_a.to_excel(p_a, index=False)

    mv_a, _, reps_a = load_shanghai_t1dm_multivariate_dataset(tmp_path)
    assert len(reps_a) == 1
    # Verify pump suspension mapped strictly to `0.0 U/hr` (NOT forward-filled as `0.6 U/hr`!)
    t_susp = t0 + timedelta(minutes=60)
    bas_at_susp = float(mv_a.loc[mv_a["timestamp"] == t_susp, "active_basal_u_hr"].iloc[0])
    assert bas_at_susp == 0.0

    exo_mean = [2.4, 0.1, 10.0, 0.6, 0.0, 0.0]
    exo_std = [3.7, 0.15, 19.2, 1.0, 0.7, 0.7]
    bun_a = extract_shanghai_t1dm_multihorizon_eval_bundle(mv_a, exo_mean, exo_std)
    assert len(bun_a["X"]) > 0

    # Perturb future CGM at index `m = 7` (`t0 + 105m`) from `141.0` to `450.0` and verify
    # origin `m = 6` (`t0 + 90m`) input window `X` is bit-for-bit identical (`0.0` ulp lookahead!)
    df_b = df_a.copy()
    df_b.loc[7, "CGM (mg / dl)"] = 450.0
    df_b.to_excel(p_a, index=False)

    mv_b, _, _ = load_shanghai_t1dm_multivariate_dataset(tmp_path)
    bun_b = extract_shanghai_t1dm_multihorizon_eval_bundle(mv_b, exo_mean, exo_std)

    t_orig_m6 = np.datetime64(t0 + timedelta(minutes=90), "ns")
    i_a = int(np.flatnonzero(bun_a["origin_ts"] == t_orig_m6)[0])
    i_b = int(np.flatnonzero(bun_b["origin_ts"] == t_orig_m6)[0])
    np.testing.assert_array_equal(bun_a["X"][i_a], bun_b["X"][i_b])
    # Meanwhile +15m target at m=7 reflects the raw uninterpolated 450.0 anchor
    assert bun_b["Y"][i_b, 0] == 450.0
