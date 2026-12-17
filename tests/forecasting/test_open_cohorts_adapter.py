"""Adversarial Zero-Lookahead & Unit-Conversion Tests for Multi-Cohort Clinical Adapters."""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iints.forecasting.data.open_cohorts_adapter import (
    MMOL_TO_MGDL,
    extract_aide_t1d_sensor_wear_eval_bundle,
    extract_backward_causal_multihorizon_bundle,
    extract_mtos_t1d_multihorizon_eval_bundle,
    extract_pedap_multihorizon_eval_bundle,
    extract_t1d_uom_multihorizon_eval_bundle,
    load_mtos_t1d_multivariate_dataset,
    load_pedap_pediatric_dataset,
    load_t1d_uom_multivariate_dataset,
)

EXO_MEAN = [0.0] * 6
EXO_STD = [1.0] * 6


def test_backward_causal_15m_extractor_has_zero_ulp_future_dependence() -> None:
    """Perturbing all 15-min FreeStyle readings after t_0 must leave X(t_0) bit-for-bit identical."""
    t0 = pd.Timestamp("2024-06-01 12:00:00")
    ts = [t0 + datetime.timedelta(minutes=15 * k) for k in range(-8, 12)]
    n = len(ts)
    base_g = np.linspace(110.0, 195.0, n)

    def _make_df(g_vals: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "subject_id": "S15",
                "timestamp": pd.DatetimeIndex(ts),
                "glucose_mgdl": g_vals,
                "is_valid": np.ones(n, dtype=bool),
                "iob_units": np.linspace(0.5, 1.5, n),
                "insulin_activity": np.full(n, 0.02),
                "cob_grams": np.linspace(20.0, 0.0, n),
                "carb_ra": np.full(n, 0.3),
                "circadian_sin": np.zeros(n),
                "circadian_cos": np.ones(n),
            }
        )

    b1 = extract_backward_causal_multihorizon_bundle(_make_df(base_g), EXO_MEAN, EXO_STD)
    pert_g = base_g.copy()
    # Wildly perturb every timestamp strictly > t0 (indices > 8)
    pert_g[9:] = [390.0, 45.0, 380.0, 50.0, 370.0, 55.0, 360.0, 60.0, 350.0, 65.0, 340.0]
    b2 = extract_backward_causal_multihorizon_bundle(_make_df(pert_g), EXO_MEAN, EXO_STD)

    idx1 = int(np.flatnonzero(b1["origin_ts"] == np.datetime64(t0))[0])
    idx2 = int(np.flatnonzero(b2["origin_ts"] == np.datetime64(t0))[0])
    np.testing.assert_array_equal(b1["X"][idx1], b2["X"][idx2])
    # And target Y at t0 reflects raw uninterpolated future anchors
    assert b2["Y"][idx2, 0] == pytest.approx(390.0)
    assert b2["Y"][idx2, 1] == pytest.approx(45.0)


def test_mtos_retroactive_carb_edit_does_not_leak_before_edit_time(tmp_path: Path) -> None:
    """A meal eaten at t=60m but edited/entered at t=120m must have COB == 0 at t=90m."""
    pytest.importorskip("pyarrow", reason="pyarrow optional research extra required for Parquet test")
    n = 60
    ms = np.arange(n, dtype=np.int64) * 300_000  # 5-min steps
    carbs = np.full(n, np.nan)
    carbs[12] = 65.0  # eaten at 60 min (3,600,000 ms)
    upd_ms = pd.array([None] * n, dtype="Int64")
    upd_ms[12] = 7_200_000  # entered retroactively at 120 min!

    df = pd.DataFrame(
        {
            "id": ["P99"] * n,
            "is_test": [True] * n,
            "elapsed_ms_from_enrollment_midnight": ms,
            "user_updated_carbs_elapsed_ms": upd_ms,
            "cgm": np.linspace(100.0, 160.0, n),
            "basal": np.full(n, 0.05),
            "basal_rate_delivered_u_per_hr": np.full(n, 0.60),
            "scheduled_basal": np.full(n, 0.60),
            "bolus": np.zeros(n),
            "carbs": carbs,
            "steps": np.full(n, 50.0),
            "heartrate": np.full(n, 78.0),
            "calories_burned": np.full(n, 6.0),
            "workout_duration": np.zeros(n),
            "total_daily_doses": np.full(n, 32.0),
        }
    )
    pq_path = tmp_path / "mtos_mock.parquet"
    df.to_parquet(pq_path)

    canon, qual, summaries = load_mtos_t1d_multivariate_dataset(pq_path)
    assert len(qual.subjects) == 1
    assert summaries[0].retroactive_carb_edits_delayed == 1
    # At index 18 (90 min < 120 min edit timestamp), COB MUST be strictly 0.0!
    assert float(canon.loc[18, "cob_grams"]) == 0.0
    # At index 25 (125 min >= 120 min edit timestamp), COB is strictly positive!
    assert float(canon.loc[25, "cob_grams"]) > 40.0

    bundle = extract_mtos_t1d_multihorizon_eval_bundle(canon, EXO_MEAN, EXO_STD)
    assert bundle["X"].shape[1:] == (12, 7)
    assert np.all(bundle["trailing_30m_steps"] == pytest.approx(300.0))


def test_uom_mmol_conversion_corrupt_masking_long_acting_and_garmin_end_causality(tmp_path: Path) -> None:
    """Verify UK mmol/L*18.0182, 0.10 mmol/L outlier rejection, L-basal /24h, and Garmin start+duration."""
    study = tmp_path / "study"
    (study / "Glucose Data").mkdir(parents=True)
    (study / "Insulin Data" / "Basal Data").mkdir(parents=True)
    (study / "Insulin Data" / "Bolus Data").mkdir(parents=True)
    (study / "Nutrition Data").mkdir(parents=True)
    (study / "Activity Data").mkdir(parents=True)

    t0 = pd.Timestamp("2023-10-15 08:00:00")
    rows_g = []
    for k in range(50):
        tk = t0 + datetime.timedelta(minutes=5 * k)
        val = 0.10 if k == 2 else 6.0  # 0.10 mmol/L = 1.8 mg/dL -> must be masked invalid!
        rows_g.append({"bg_ts": tk.strftime("%d/%m/%Y %H:%M"), "value": val})
    pd.DataFrame(rows_g).to_csv(study / "Glucose Data" / "UoMGlucose9901.csv", index=False)

    pd.DataFrame(
        [{"basal_ts": t0.strftime("%d/%m/%Y %H:%M"), "basal_dose": 24.0, "insulin_kind": "L"}]
    ).to_csv(study / "Insulin Data" / "Basal Data" / "UoMBasal9901.csv", index=False)
    pd.DataFrame([{"bolus_ts": t0.strftime("%d/%m/%Y %H:%M"), "bolus_dose": 2.0}]).to_csv(
        study / "Insulin Data" / "Bolus Data" / "UoMBolus9901.csv", index=False
    )
    pd.DataFrame(
        [{"meal_ts": t0.strftime("%d/%m/%Y %H:%M"), "meal_type": "Breakfast", "meal_tag": "Oats", "carbs_g": 40, "prot_g": 8, "fat_g": 5, "fibre_g": 4}]
    ).to_csv(study / "Nutrition Data" / "UoMNutrition9901.csv", index=False)

    # Garmin 15-min activity block starting at 09:00 (`duration_s = 900` -> observable ONLY at >= 09:15!)
    t_act = t0 + datetime.timedelta(minutes=60)
    pd.DataFrame(
        [{"activity_ts": t_act.strftime("%d/%m/%Y %H:%M"), "duration_s": 900, "step_count": 1500, "met": 6.5}]
    ).to_csv(study / "Activity Data" / "UoMActivity9901.csv", index=False)

    canon, _, summaries = load_t1d_uom_multivariate_dataset(study)
    assert summaries[0].basal_modality == "MDI_long_acting_L"
    assert summaries[0].median_basal_u_hr == pytest.approx(1.0)  # 24 U / 24 h = 1.0 U/hr
    assert not bool(canon.loc[2, "is_valid"])  # 0.10 mmol/L rejected!
    assert float(canon.loc[3, "glucose_mgdl"]) == pytest.approx(6.0 * MMOL_TO_MGDL)

    # At k=14 (09:10, inside the 09:00-09:15 Garmin block), steps MUST still be 0 (end-of-block causality!)
    assert float(canon.loc[14, "trailing_30m_steps"]) == 0.0
    # At k=15 (09:15, block completed), steps == 1500!
    assert float(canon.loc[15, "trailing_30m_steps"]) == pytest.approx(1500.0)

    bundle = extract_t1d_uom_multihorizon_eval_bundle(canon, EXO_MEAN, EXO_STD)
    assert len(bundle["X"]) > 0


def test_pedap_and_aide_adapters_parse_pipe_delimited_tables(tmp_path: Path) -> None:
    """Verify PEDAP toddler (age 3, ~0.15 U/hr) and AIDE-T1D Dexcom G6 session wear reconstruction."""
    ped = tmp_path / "pedap"
    ped.mkdir()
    pd.DataFrame([{"RecID": 1, "PtID": 7, "SiteID": 1, "EnrollDt": "1/1/2021", "RandDt": "1/2/2021", "PtStatus": "Completed", "TrtGroup": "CLC", "AgeAsofEnrollDt": 3}]).to_csv(
        ped / "PtRoster.txt", sep="|", index=False
    )
    t0 = pd.Timestamp("2021-01-05 00:00:00")
    cgm_rows = [
        {"PtID": 7, "RecID": k, "DeviceDtTm": (t0 + datetime.timedelta(minutes=5 * k)).strftime("%m/%d/%Y %I:%M:%S %p"), "CGMValue": 125 + (k % 7), "HighLowIndicator": 0}
        for k in range(60)
    ]
    pd.DataFrame(cgm_rows).to_csv(ped / "PEDAPTandemCGMDATAGXB.txt", sep="|", index=False)
    pd.DataFrame([{"RecID": 1, "PtID": 7, "DeviceDtTm": t0.strftime("%m/%d/%Y %I:%M:%S %p"), "BasalRate": 0.15}]).to_csv(
        ped / "PEDAPTandemBASALDELIVERY.txt", sep="|", index=False
    )
    pd.DataFrame(
        [{"PtID": 7, "RecID": 1, "BolusID": 1, "DeviceDtTm": t0.strftime("%m/%d/%Y %I:%M:%S %p"), "BolusAmount": 0.35, "CarbAmount": 12.0, "BolusType": "Standard", "Duration": 0, "ExtendedBolusPortion": 0}]
    ).to_csv(ped / "PEDAPTandemBolusDelivered.txt", sep="|", index=False)

    p_canon, _, p_sum = load_pedap_pediatric_dataset(ped)
    assert p_sum[0].age_years == 3
    assert p_sum[0].median_basal_u_hr == pytest.approx(0.15)
    p_bun = extract_pedap_multihorizon_eval_bundle(p_canon, EXO_MEAN, EXO_STD)
    assert np.all(p_bun["age_years"] == 3)

    # AIDE-T1D mock with Calibration row (must be ignored) and Day-1 new transmitter (`TransTime = 7500 s`)
    aide = tmp_path / "aide"
    aide.mkdir()
    aide_rows = []
    for k in range(55):
        tk = t0 + datetime.timedelta(minutes=5 * k)
        aide_rows.append(
            {
                "RecID": k,
                "PtID": 52,
                "TransmitterID": "8K8GEY",
                "DataDtTm": tk.strftime("%m/%d/%Y %I:%M:%S %p"),
                "RecordType": "CGM",
                "GlucValue": 140.0,
                "TransTime": 7500 + 300 * k,
                "Unusable": False,
            }
        )
    # Inject a fingerstick calibration row at same window -> must be excluded
    aide_rows.append(
        {
            "RecID": 999,
            "PtID": 52,
            "TransmitterID": "8K8GEY",
            "DataDtTm": (t0 + datetime.timedelta(minutes=12)).strftime("%m/%d/%Y %I:%M:%S %p"),
            "RecordType": "Calibration",
            "GlucValue": 299.0,
            "TransTime": 8220,
            "Unusable": False,
        }
    )
    pd.DataFrame(aide_rows).to_csv(aide / "AIDEDeviceCGM.txt", sep="|", index=False)
    a_bun, a_sum = extract_aide_t1d_sensor_wear_eval_bundle(aide, EXO_MEAN, EXO_STD)
    assert a_sum.day1_windows == a_sum.total_eval_windows
    assert a_sum.day1_windows > 0
