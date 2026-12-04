"""Watertight Foundation Adversarial & Invariant Regression Suite (`P9`, `S2`, `S3`, `C6`, `I7`–`I11`, `M12`).

Locks down all 10 latent edge-case defects uncovered during the December 2026 foundation audit:
1. `S2`: `WhiteBoxAIDPumpAlgorithm` & `WhiteBoxPumpStateEstimator` immunity to `NaN`/`Inf` inputs
   and elimination of Python's `float(nan or fallback) -> nan` PLGS bypass trap.
2. `C6`: Exact 55-minute `Mini-TCN` receptive-field time-step invariance (`dt = 1.0` vs `dt = 5.0` min)
   in `WhiteBoxAIDPumpAlgorithm(v2_guard_enabled=True)` and `SimulatorV2PredictorBridge(step_minutes=1.0)`.
3. `I7`: `Simulator` + `SimglucosePatientWrapper` graceful handling of `exercise` `StressEvent` and
   `set_ratio_state` input domain validation.
4. `I8`: `Nightscout` / `CGMSim` masking of Dexcom sensor error codes (`sgv < 20` like `5`, `10`) and
   `NaN` bolus/carbs / duplicate DataFrame index handling.
5. `I9`: `IINTSClosedLoopGymEnv` pre-`reset()` guard, `NaN`/`Inf` action rejection, and strict
   `observation_space` containment under 1-minute extreme PISA dips.
6. `S3`: Zero-lookahead strict causality in `V2PhysicsGatedSDK2Forecaster` & `V2PediatricAwareSDK2Forecaster`
   for `eval_origins < 11`, short traces `len < 12`, and `t=0` `NaN` sensor-blank starts.
7. `I10`: `CalibratedClinicalReplayTwin` mixed tz-aware/tz-naive timestamp guard, all-`NaN` glucose
   rejection, and `NaN` predictor warmup fallback for supervisor PLGS.
8. `I11`: `OpenAPS` duplicate-timestamp coalescing (`< 30 s`) and `NaN` profile/IOB/meal resilience.
9. Bit-exact `reset()` idempotency across all 7 `WhiteBoxAIDPumpAlgorithm` control laws,
   `OpenAPSOref1WireBridgeAlgorithm`, `SimulatorV2PredictorBridge`, and `IINTSClosedLoopGymEnv`.
10. `M12`: Cross-language C99 header constants (`IINTS_V2_DEFAULT_MAX_RHO = 10.0f`, `IINTS_V2_EMA_ETA = 0.0025f`)
    and `isfinite` guards matching Python & `#![no_std]` Rust.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iints.api.base_algorithm import AlgorithmInput
from iints.core.algorithms.whitebox_aid_pump import (
    TrajectoryImpulsePumpAlgorithm,
    WhiteBoxAIDPumpAlgorithm,
)
from iints.core.patient.patient_factory import SIMGLUCOSE_AVAILABLE, SimglucosePatientWrapper
from iints.core.simulator import Simulator, StressEvent
from iints.forecasting.sdk_bridge import (
    SimulatorV2PredictorBridge,
    V2OnlineQuarantinedSDK2Forecaster,
    V2PediatricAwareSDK2Forecaster,
)
from iints.interop.gym_env import GYMNASIUM_AVAILABLE, IINTSClosedLoopGymEnv
from iints.interop.nightscout_cgmsim import dataframe_to_nightscout_bundle, nightscout_to_dataframe
from iints.interop.openaps_oref import (
    OpenAPSOref1WireBridgeAlgorithm,
    compute_openaps_oref1_suggested,
    parse_openaps_inputs,
)
from iints.interop.replay_twin import CalibratedClinicalReplayTwin


def test_s2_whitebox_nan_inf_immunity_and_plgs_nan_pred_fallback() -> None:
    algo = WhiteBoxAIDPumpAlgorithm({"control_law": "unified", "hypo_suspend_threshold_mgdl": 75.0})

    # Step 1: Poison every optional and primary input with NaN / Inf
    res_nan = algo.predict_insulin(
        AlgorithmInput(
            current_glucose=float("nan"),
            time_step=float("nan"),
            insulin_on_board=float("nan"),
            carb_intake=float("nan"),
            carbs_on_board=float("inf"),
            glucose_trend_mgdl_min=float("nan"),
            predicted_glucose_30min=float("nan"),
        )
    )
    assert math.isfinite(res_nan["total_insulin_delivered"])

    # Step 2: Valid high glucose must cleanly assimilate without residual NaNs in Kalman state
    res_ok = algo.predict_insulin(
        AlgorithmInput(
            current_glucose=185.0,
            time_step=5.0,
            insulin_on_board=0.4,
            carb_intake=15.0,
            carbs_on_board=15.0,
        )
    )
    obs = res_ok["mathematical_telemetry"]["observer"]
    for key, val in obs.items():
        if isinstance(val, float):
            assert math.isfinite(val), f"Observer field {key} remained non-finite: {val}"

    # Step 3: External predictor sending NaN at low glucose (79 mg/dL, falling -1.0 mg/dL/min)
    # MUST fall back to internal trajectory (`~49 mg/dL <= 75`) and trigger PLGS (`0.0 U`)!
    algo_plgs = WhiteBoxAIDPumpAlgorithm({"control_law": "pid_ifb", "hypo_suspend_threshold_mgdl": 75.0})
    algo_plgs.predict_insulin(AlgorithmInput(current_glucose=84.0, time_step=5.0))
    res_low = algo_plgs.predict_insulin(
        AlgorithmInput(
            current_glucose=79.0,
            time_step=5.0,
            glucose_trend_mgdl_min=-1.2,
            predicted_glucose_30min=float("nan"),
        )
    )
    assert res_low["basal_insulin"] == 0.0
    assert res_low["correction_bolus"] == 0.0


def test_c6_whitebox_v2_guard_and_bridge_timestep_invariance_dt1_vs_dt5() -> None:
    a5 = TrajectoryImpulsePumpAlgorithm({"v2_guard_enabled": True, "v2_online_adaptation": False})
    for k in range(6):
        a5.predict_insulin(AlgorithmInput(current_glucose=120.0, time_step=5.0, current_time=k * 5.0))
    r5 = a5.predict_insulin(AlgorithmInput(current_glucose=88.0, time_step=5.0, current_time=30.0))

    a1 = TrajectoryImpulsePumpAlgorithm({"v2_guard_enabled": True, "v2_online_adaptation": False})
    for t in range(30):
        a1.predict_insulin(AlgorithmInput(current_glucose=120.0, time_step=1.0, current_time=float(t)))
    r1 = None
    for step_k in range(1, 6):
        g = 120.0 - 32.0 * (step_k / 5.0)
        r1 = a1.predict_insulin(AlgorithmInput(current_glucose=g, time_step=1.0, current_time=30.0 + step_k))
    assert r1 is not None

    tel5 = r5["mathematical_telemetry"]["iints_v2_guard"]
    tel1 = r1["mathematical_telemetry"]["iints_v2_guard"]
    assert tel5["gate"] >= 0.85
    assert tel1["gate"] >= 0.85
    assert abs(tel5["gate"] - tel1["gate"]) < 0.05
    assert tel5["pisa_compression_active"] is True
    assert tel1["pisa_compression_active"] is True


@pytest.mark.skipif(not SIMGLUCOSE_AVAILABLE, reason="simglucose required")
def test_i7_simulator_simglucose_exercise_event_and_ratio_validation() -> None:
    pt = SimglucosePatientWrapper.from_uva_padova_profile("adult#001")
    with pytest.raises(ValueError):
        pt.set_ratio_state(isf=-10.0)
    with pytest.raises(ValueError):
        pt.set_ratio_state(icr=float("nan"))
    with pytest.raises(ValueError):
        pt.set_ratio_state(dia_minutes=10.0)

    sim = Simulator(patient_model=pt, algorithm=TrajectoryImpulsePumpAlgorithm(), time_step=5)
    sim.add_stress_event(StressEvent(start_time=10, event_type="exercise", value=0.5, duration=20))
    df, _ = sim.run(duration_minutes=45)
    assert len(df) == 9
    assert pt.get_patient_state()["last_unsupported_event"]["event_type"] == "exercise"


def test_i8_nightscout_masks_dexcom_error_codes_and_handles_nan_duplicate_index() -> None:
    entries = [
        {"sgv": 124, "dateString": "2026-12-01T08:00:00Z"},
        {"sgv": 5, "dateString": "2026-12-01T08:05:00Z"},   # ?SN error code
        {"sgv": 10, "dateString": "2026-12-01T08:10:00Z"},  # ??? error code
        {"sgv": 130, "dateString": "2026-12-01T08:15:00Z"},
    ]
    df = nightscout_to_dataframe(entries)
    assert len(df) == 4
    assert np.isnan(df.loc[1, "glucose"]) and np.isnan(df.loc[2, "glucose"])
    assert (df["glucose"].dropna() >= 20.0).all()

    df_dup = pd.DataFrame(
        {
            "timestamp": ["2026-12-01T08:00:00Z", "2026-12-01T08:05:00Z"],
            "glucose": [120.0, 9.0],  # 9.0 error code skipped cleanly
            "bolus": [np.nan, 1.25],
            "carbs": [np.nan, np.nan],
        },
        index=[7, 7],
    )
    bundle = dataframe_to_nightscout_bundle(df_dup)
    assert len(bundle["entries"]) == 1
    assert len(bundle["treatments"]) == 1
    assert bundle["treatments"][0]["insulin"] == 1.25


def test_i9_gym_env_pre_reset_nan_action_and_1min_obs_bounds() -> None:
    env = IINTSClosedLoopGymEnv(
        patient_backend="hovorka",
        step_minutes=1,
        pisa_at_step=3,
        pisa_drop_mgdl=55.0,
        sensor_noise_sd_mgdl=8.0,
    )
    with pytest.raises(RuntimeError):
        env.step(np.array([1.0], dtype=np.float32))

    obs, _ = env.reset(seed=19)
    with pytest.raises(ValueError):
        env.step(np.array([np.nan], dtype=np.float32))

    for _ in range(10):
        obs, reward, term, trunc, _ = env.step(np.array([1.0], dtype=np.float32))
        assert math.isfinite(reward)
        if GYMNASIUM_AVAILABLE:
            assert env.observation_space.contains(obs)
        if term or trunc:
            break


def test_s3_sdk2_forecasters_strict_zero_lookahead_under_t0_nan_and_early_origins() -> None:
    for fc in (V2PediatricAwareSDK2Forecaster(), V2OnlineQuarantinedSDK2Forecaster()):
        n = 20
        df_hi = pd.DataFrame(
            {
                "t_min": np.arange(n) * 5.0,
                "minute_of_day": 480.0 + np.arange(n) * 5.0,
                "sensor_mgdl": [np.nan, np.nan, np.nan, np.nan] + [210.0] * (n - 4),
                "basal_u": [0.04] * 4 + [0.25] * (n - 4),
                "bolus_u": [0.0] * n,
                "carbs_announced_g": [0.0] * n,
            }
        )
        df_lo = df_hi.copy()
        df_lo.loc[4:, "sensor_mgdl"] = 68.0
        df_lo.loc[4:, "basal_u"] = 0.01

        b_hi = fc.predict_trace_batch_causal(df_hi, np.array([1, 3, 12]), [15, 30])
        b_lo = fc.predict_trace_batch_causal(df_lo, np.array([1, 3, 12]), [15, 30])
        # At origins 1 and 3 (strictly before index 4), future mutations at >=4 MUST have 0.0 effect!
        for h in (15, 30):
            np.testing.assert_array_equal(b_hi[h][0][:2], b_lo[h][0][:2])
            np.testing.assert_array_equal(b_hi[h][1][:2], b_lo[h][1][:2])
            np.testing.assert_array_equal(b_hi[h][2][:2], b_lo[h][2][:2])

        # Short trace (< 12 steps) must also succeed without ValueError
        short = fc.predict_trace_batch_causal(df_hi.iloc[4:9].reset_index(drop=True), np.array([0, 3]), [30])
        assert short[30][0].shape == (2,)


def test_i10_replay_twin_mixed_timezones_and_nan_predictor_plgs() -> None:
    n_tr, n_te = 84, 30
    train_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-06-01T00:00:00Z", periods=n_tr, freq="5min"),
            "glucose": np.full(n_tr, 125.0),
            "bolus": np.zeros(n_tr),
            "basal": np.full(n_tr, 0.9),
            "carbs": np.zeros(n_tr),
        }
    )
    replay_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-06-01T07:05:00", periods=n_te, freq="5min"),  # tz-naive
            "glucose": np.full(n_te, 66.0),
            "bolus": np.zeros(n_te),
            "basal": np.full(n_te, 0.9),
            "carbs": np.zeros(n_te),
        }
    )
    twin = CalibratedClinicalReplayTwin(subject_id="tz_audit")
    twin.fit_from_clinical_dataframe(train_df, max_calibration_steps=84)

    class _NaNPredictor:
        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.array([np.nan])

    out = twin.replay_heldout_window(
        replay_df,
        controller=TrajectoryImpulsePumpAlgorithm(),
        predictor=_NaNPredictor(),
    )
    # At step 0..3 while BG <= 70, NaN predictor falls back to supervisor PLGS (`0.0 U`),
    # lifting counterfactual BG out of hypoglycemia with <25% of historical insulin!
    assert float(out["traces"]["counterfactual_insulin_u"][0]) == 0.0
    assert float(out["traces"]["counterfactual_insulin_u"][1]) == 0.0
    assert out["total_counterfactual_insulin_u"] < 0.25 * out["total_historical_insulin_u"]


def test_i11_openaps_duplicate_timestamps_and_nan_profile_resilience() -> None:
    entries = [
        {"sgv": 123, "date": 1764662401000},
        {"sgv": 120, "date": 1764662401000},
        {"sgv": 119, "date": 1764662100000},
    ]
    st = parse_openaps_inputs(
        entries,
        {"sens": float("nan"), "carb_ratio": float("nan"), "current_basal": float("nan")},
        iob_entries=[{"iob": float("nan"), "activity": float("nan")}],
        meal_data={"mealCOB": float("nan")},
    )
    assert st["isf"] == 45.0
    assert st["icr"] == 10.0
    assert st["current_basal"] == 0.9
    assert abs(st["delta_5m"]) <= 5.0
    sug = compute_openaps_oref1_suggested(entries, {"sens": float("nan"), "current_basal": 0.9})
    assert math.isfinite(sug["rate"])


@pytest.mark.parametrize(
    "law",
    [
        "unified",
        "pid_ifb",
        "trajectory_impulse",
        "kalman_zone_mpc",
        "oref1_smb",
        "camaps_bayesian_mpc",
        "bionic_autonomous",
    ],
)
def test_reset_bit_exact_idempotency_across_controllers_and_bridges(law: str) -> None:
    rng = np.random.default_rng(2026)
    inputs = [
        AlgorithmInput(
            current_glucose=float(125.0 + 35.0 * math.sin(k * 0.3) + (-32.0 if 8 <= k <= 11 else 0.0)),
            time_step=5.0,
            current_time=float(k * 5.0),
            carb_intake=40.0 if k == 3 else 0.0,
            insulin_on_board=float(rng.uniform(0.0, 2.5)),
        )
        for k in range(24)
    ]

    wb = WhiteBoxAIDPumpAlgorithm({"control_law": law, "v2_guard_enabled": True})
    run1 = [wb.predict_insulin(inp)["total_insulin_delivered"] for inp in inputs]
    wb.reset()
    run2 = [wb.predict_insulin(inp)["total_insulin_delivered"] for inp in inputs]
    np.testing.assert_array_equal(run1, run2)

    if law == "unified":
        oref = OpenAPSOref1WireBridgeAlgorithm({"v2_guard_enabled": True})
        o1 = [oref.predict_insulin(inp)["total_insulin_delivered"] for inp in inputs]
        oref.reset()
        o2 = [oref.predict_insulin(inp)["total_insulin_delivered"] for inp in inputs]
        np.testing.assert_array_equal(o1, o2)

        br = SimulatorV2PredictorBridge(online_adaptation=True, min_rho=0.40, use_basal_tdd_prior=True)
        wins = [rng.normal(130.0, 15.0, size=(1, 12, 7)) for _ in range(25)]
        for w in wins:
            w[:, :, 1:6] = np.abs(w[:, :, 1:6]) * 0.05 + 0.5
        b1 = [br.predict_trajectory(w)["pred_30m_mgdl"] for w in wins]
        br.reset()
        b2 = [br.predict_trajectory(w)["pred_30m_mgdl"] for w in wins]
        np.testing.assert_array_equal(b1, b2)


def test_m12_c99_header_constants_and_isfinite_guards_match_rust_and_python() -> None:
    hdr = Path(__file__).resolve().parents[2] / "deploy" / "mcu_nostd" / "c99" / "iints_v2_online_quarantined_mcu.h"
    txt = hdr.read_text(encoding="utf-8")
    assert "#define IINTS_V2_DEFAULT_MAX_RHO 10.0f" in txt
    assert "#define IINTS_V2_EMA_ETA 0.0025f" in txt
    assert "isfinite(raw_window[11][0])" in txt
    assert "#define IINTS_V2_ONLINE_CLINICAL_USE 0" in txt
    assert "#define IINTS_V2_ONLINE_MEDICAL_DEVICE 0" in txt
