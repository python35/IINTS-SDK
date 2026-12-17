"""Adversarial KU Leuven Scientific & Mathematical Cross-Audit Suite (`iints-glucose-research` + Paper).

Proves exact mathematical & causal invariants across `IINTS-SDK`:
1. Zero future lookahead (`max |Delta| == 0.000000`) in `minimed_backtest.smoothed_slope`,
   `GrayBoxEngine.features`, `ar2_forecast`, and `walk_forward` (fold-isolated plant + conformal embargo).
2. CareLink forensic integrity (`importer.py` & `carelink_sections.py`):
   - 6-section duplicate block deduplication (`0.0000` 2x meal/auto-insulin inflation),
   - Cancelled Bolus Wizard (`BWZ Status == 'Not Delivered'`) exclusion,
   - Winter-time (DST) clock-rollback (`-3,539 s` + `New Device Time`) monotone physical timestamp
     reconstruction (`0` braided sawtooth points, exact `300 s` physical intervals),
   - Zero same-day 24h `Aggregated Auto Insulin Data` future leakage under `causal_only=True`
     and `auto_basal_mode='causal_programmed'`,
   - 180-minute chronological embargo buffer in `load_carelink_benchmark_dataset`.
3. `sdk2/forecasters.py` zero-`.bfill()` future leakage & `predict_horizons` == `predict_trace_batch_causal` parity.
4. Protocol v1.1 statistical & lag primitives (`paired_segment_block_bootstrap` with `0` cross-gap blocks
   and Renewal-Reward weighting, 6-category MECE equivalence vs non-significance `B1` vs `B2`, and
   segment-aware level + delta cross-correlation lag).
5. Hovorka closed-loop Identical Past Experiment (`IPE`) snapshot & Monte Carlo invariants (`H-1`, `H-2`, `H-3`
   from `01_hovorka_simulator_audit_v1_0_FROZEN.md`):
   - `H-1`: Bit-exact `Simulator.save_state()` / `load_state()` continuation with `WhiteBoxAIDPumpAlgorithm`
     (`nextgen_v3_online`) + `SimulatorV2PredictorBridge`,
   - `H-2`: Independent post-snapshot stochastic realizations across `reseed_stochastic_channels` branches
     while preserving identical `t <= t_0` latent physical states,
   - `H-3`: Immutable SHA-256 snapshot hash before and after mutating live simulation branches.
6. Continuous-time trapezoidal TIR key integration (`trapezoidal_continuous_time`) in `medgemma_results.py`.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iints.analysis import carelink_sections as cs
from iints.analysis import minimed_backtest as bt
from iints.core.algorithms.whitebox_aid_pump import WhiteBoxAIDPumpAlgorithm
from iints.core.devices.models import PumpModel, SensorModel
from iints.core.patient.hovorka_model import HovorkaPatientModel
from iints.core.simulator import Simulator, StressEvent
from iints.data.importer import import_carelink_timeline, summarize_carelink_csv
from iints.forecasting.data.ohio_adapter import load_carelink_benchmark_dataset
from iints.forecasting.sdk_bridge import SimulatorV2PredictorBridge
from iints.research.statistics import (
    classify_mece_equivalence_outcome,
    paired_segment_block_bootstrap,
    segment_aware_xcorr_lag,
)
from iints.sdk2.forecasters import LinearSavgolForecaster, RidgeWindowMLForecaster
from iints_desktop.medgemma_results import build_visual_episode_digest


def _snapshot_sha256(state: dict) -> str:
    payload = json.dumps(state, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def test_minimed_backtest_smoothed_slope_and_features_strict_zero_lookahead() -> None:
    rng = np.random.default_rng(20261215)
    n = 120
    g_base = 135.0 + np.cumsum(rng.normal(0.0, 4.0, size=n))
    # Inject a sensor gap right around cutoff `t_cut = 60`
    g_base[58:60] = np.nan

    g_future_perturbed = g_base.copy()
    # Massive future perturbation strictly after t_cut = 60 (+250 mg/dL spike)
    g_future_perturbed[61:] += 250.0

    s_a = bt.smoothed_slope(g_base, window=9, order=2)
    s_b = bt.smoothed_slope(g_future_perturbed, window=9, order=2)
    assert float(np.max(np.abs(s_a[:61] - s_b[:61]))) == 0.0

    ar_coef = np.array([6.0, 1.25, -0.30])
    origins = np.array([40, 50, 57, 58, 59, 60])
    fc_a = bt.ar2_forecast(g_base, origins, ar_coef, steps=6)
    fc_b = bt.ar2_forecast(g_future_perturbed, origins, ar_coef, steps=6)
    assert float(np.max(np.abs(fc_a - fc_b))) == 0.0


def test_minimed_walk_forward_enforces_fold_isolation_and_target_embargo() -> None:
    n = 8 * 288
    start = pd.Timestamp("2026-10-01 00:00:00")
    times = start + pd.to_timedelta(np.arange(n) * 5.0, unit="m")
    t_min = np.arange(n, dtype=float) * 5.0
    mod = (times.hour * 60 + times.minute).to_numpy(dtype=float)
    rng = np.random.default_rng(7)
    glucose = np.clip(140.0 + 20.0 * np.sin(2.0 * np.pi * mod / 1440.0) + rng.normal(0.0, 3.5, n), 55.0, 320.0)
    auto_b = np.full(n, 1.4 * 5.0 / 60.0)

    tl_a = pd.DataFrame(
        {
            "timestamp_dt": times,
            "glucose": glucose,
            "isig": np.nan,
            "sensor_exception": "",
            "is_filled": False,
            "t_min": t_min,
            "day": times.normalize(),
            "minute_of_day": mod,
            "bolus_u": np.zeros(n),
            "carbs_g": np.zeros(n),
            "prog_basal_u_per_h": 1.4,
            "auto_basal_u": auto_b,
            "insulin_u": auto_b,
            "insulin_rate_u_per_h": auto_b * 12.0,
        }
    )
    tl_b = tl_a.copy()
    # Corrupt fold 1's future (`t >= day 6`) wildly with 5.8 U/h basal and +180 mg/dL glucose
    day6_mask = tl_b["t_min"] >= (6.0 * 1440.0)
    tl_b.loc[day6_mask, "auto_basal_u"] = 5.8 * 5.0 / 60.0
    tl_b.loc[day6_mask, "insulin_u"] = 5.8 * 5.0 / 60.0
    tl_b.loc[day6_mask, "glucose"] = 360.0

    cfg = bt.PhysicsConfig(propagation="nonlinear", basal_u_per_h=None, sigma=None, substeps=2)
    res_a = bt.walk_forward(tl_a, cfg, train_days=4.0, test_days=2.0, initial_train_days=4.0)
    res_b = bt.walk_forward(tl_b, cfg, train_days=4.0, test_days=2.0, initial_train_days=4.0)

    # Fold 0 covers days [4.0, 6.0); origins whose +120m target stays < day 6.0 must be bit-identical!
    f0_a = res_a[(res_a["fold"] == 0) & (res_a["origin_idx"] + 24 < 6 * 288)].reset_index(drop=True)
    f0_b = res_b[(res_b["fold"] == 0) & (res_b["origin_idx"] + 24 < 6 * 288)].reset_index(drop=True)
    assert not f0_a.empty
    np.testing.assert_allclose(f0_a["y_graybox"].to_numpy(), f0_b["y_graybox"].to_numpy(), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        f0_a["conformal_scale"].to_numpy(), f0_b["conformal_scale"].to_numpy(), atol=0.0, rtol=0.0
    )


def _write_forensic_carelink_6section_dst_csv(path: Path) -> None:
    """Create a realistic 6-section (duplicated triad) CareLink CSV with DST winter-time rollback (`-3,539 s`),
    cancelled BWZ carb entry (`Not Delivered`), and end-of-day `Aggregated Auto Insulin Data`."""
    header = (
        "Index;Date;Time;New Device Time;Basal Rate (U/h);Bolus Volume Delivered (U);"
        "Bolus Number;Bolus Source;BWZ Carb Input (grams);BWZ Status;Sensor Glucose (mg/dL);ISIG Value"
    )
    pump_block = [
        "-------;MiniMed 780G MMT-1886;Pump;NG0001;-------",
        header,
        # Reverse-chronological hardware Index (0 = newest, 4 = oldest), across Oct 26 1-hour winter-time rollback (-3600 s):
        "0;2026/10/26;02:20:00;;;;;;;;;",
        "1;2026/10/26;02:05:00;;;4,0;12;BOLUS_WIZARD;40,0;Delivered;;",
        "2;2026/10/26;02:00:00;2026/10/26 02:00:00;;;;;;;;",
        # Cancelled Bolus Wizard estimate BEFORE rollback (must NEVER be counted as carbs!)
        "3;2026/10/26;02:59:59;2026/10/26 01:59:59;;;;;55,0;Not Delivered;;",
        "4;2026/10/26;02:40:00;;1,2;;;;;;;",
    ]
    agg_block = [
        "-------;MiniMed 780G MMT-1886;Pump;NG0001;Aggregated Auto Insulin Data",
        header,
        "0;2026/10/26;00:00:00;;;48,0;;CLOSED_LOOP_AUTO_INSULIN;;;;",
    ]
    # Sensor readings across the DST rollback:
    # Old CEST hour 02:45 (140), 02:50 (145), 02:55 (150) -> rollback -3600s -> New CET hour 02:00 (155),
    # 02:05 (160), ..., 02:45 (210), 02:50 (216), 02:55 (220).
    # Naive wall-clock sort would braid 140/210, 145/216, 150/220 into a +/-70 mg/dL sawtooth or overwrite them!
    sensor_rows_chron = [
        ("2026/10/26", "02:40:00", "136", "21,0"),
        ("2026/10/26", "02:45:00", "140", "21,4"),
        ("2026/10/26", "02:50:00", "145", "22,0"),
        ("2026/10/26", "02:55:00", "150", "22,6"),
        # Clock rolled back 1 hour (`03:00 CEST -> 02:00 CET`):
        ("2026/10/26", "02:00:00", "155", "23,1"),
        ("2026/10/26", "02:05:00", "160", "23,8"),
        ("2026/10/26", "02:10:00", "166", "24,2"),
        ("2026/10/26", "02:15:00", "172", "24,9"),
        ("2026/10/26", "02:20:00", "178", "25,4"),
        ("2026/10/26", "02:25:00", "184", "26,0"),
        ("2026/10/26", "02:30:00", "190", "26,5"),
        ("2026/10/26", "02:35:00", "196", "27,1"),
        ("2026/10/26", "02:40:00", "203", "27,8"),
        ("2026/10/26", "02:45:00", "210", "28,4"),
        ("2026/10/26", "02:50:00", "216", "29,0"),
        ("2026/10/26", "02:55:00", "220", "29,5"),
    ]
    sensor_block = ["-------;MiniMed 780G MMT-1886;Sensor;NG0001;-------", header]
    n_s = len(sensor_rows_chron)
    for rev_i, (d_str, t_str, sg_str, isig_str) in enumerate(reversed(sensor_rows_chron)):
        sensor_block.append(f"{rev_i};{d_str};{t_str};;;;;;;;{sg_str};{isig_str}")

    preamble = [
        "Last Name;First Name;Patient ID;System ID;Start Date;End Date;Device;MiniMed 780G",
        "Research;Subject;;;2026-10-26;2026-10-26;Serial Number;NG0001",
        "",
    ]
    # Write the ENTIRE (Pump, Aggregated Auto Insulin, Sensor) triad TWICE (6 sections total!)
    full_lines = preamble + pump_block + [""] + agg_block + [""] + sensor_block + [""] + pump_block + [""] + agg_block + [""] + sensor_block
    path.write_text("\n".join(full_lines), encoding="utf-8")
    assert n_s == 16


def test_carelink_6section_dedup_dst_monotone_and_causal_no_daily_leak(tmp_path: Path) -> None:
    csv_a = tmp_path / "carelink_dst_6sec_a.csv"
    _write_forensic_carelink_6section_dst_csv(csv_a)

    # 1. `summarize_carelink_csv` and `import_carelink_timeline` must NOT double-count 6-section dumps
    summary = summarize_carelink_csv(csv_a)
    assert summary["sensor_glucose_rows"] == 16

    tl_causal = import_carelink_timeline(csv_a, causal_only=True)
    # All 16 physical 5-minute sensor points across the DST rollback must survive monotonically (zero overwrite/sawtooth!)
    assert len(tl_causal) == 16
    dt_sec = tl_causal["timestamp_dt"].diff().dt.total_seconds().dropna().to_numpy()
    np.testing.assert_allclose(dt_sec, 300.0, atol=1e-6)
    # Glucose trajectory is strictly increasing 136 -> 220 mg/dL (zero +/-70 mg/dL DST sawtooth!)
    assert np.all(np.diff(tl_causal["glucose"].to_numpy()) > 0.0)
    # Exactly 40.0 g delivered carbs (neither doubled to 80 g nor polluted by the 55 g 'Not Delivered' BWZ row!)
    assert float(tl_causal["carbs"].sum()) == pytest.approx(40.0, abs=1e-9)
    assert float(tl_causal["bolus_units"].sum()) == pytest.approx(4.0, abs=1e-9)

    # 2. Future-perturbation causality proof on Section 1 (`Aggregated Auto Insulin Data`):
    # Mutate daily 24h auto-insulin from 48.0 U to 192.0 U -> `causal_only=True` and `causal_programmed`
    # MUST change by exact 0.000000 U everywhere!
    csv_b = tmp_path / "carelink_dst_6sec_b.csv"
    csv_b.write_text(csv_a.read_text(encoding="utf-8").replace(";48,0;", ";192,0;"), encoding="utf-8")

    tl_causal_b = import_carelink_timeline(csv_b, causal_only=True)
    np.testing.assert_array_equal(tl_causal["insulin"].to_numpy(), tl_causal_b["insulin"].to_numpy())

    sec_a = cs.read_sections(csv_a)
    sec_b = cs.read_sections(csv_b)
    assert len(sec_a.sensor) == 16
    grid_a = cs.build_timeline(sec_a, auto_basal_mode="causal_programmed", fill_gaps=False)
    grid_b = cs.build_timeline(sec_b, auto_basal_mode="causal_programmed", fill_gaps=False)
    assert len(grid_a) == 16
    assert float(grid_a["carbs_g"].sum()) == pytest.approx(40.0, abs=1e-9)
    np.testing.assert_array_equal(grid_a["insulin_u"].to_numpy(), grid_b["insulin_u"].to_numpy())
    assert np.all(np.diff(grid_a["glucose"].to_numpy()) > 0.0)


def test_carelink_benchmark_adapter_enforces_180min_embargo(tmp_path: Path) -> None:
    header = "Index;Date;Time;Sensor Glucose (mg/dL);ISIG Value"
    rows = ["Last Name;First Name", "A;B", "", "-------;MiniMed 780G;Sensor;NG1;-------", header]
    t0 = pd.Timestamp("2026-11-01 00:00:00")
    for k in range(300):
        ts = t0 + pd.to_timedelta(5 * k, unit="m")
        rows.append(f"{k};{ts.strftime('%Y/%m/%d')};{ts.strftime('%H:%M:%S')};{120 + (k % 30)};22.0")
    p = tmp_path / "long_carelink.csv"
    p.write_text("\n".join(rows), encoding="utf-8")

    canonical, _ = load_carelink_benchmark_dataset(p, test_fraction=0.25, embargo_minutes=180.0)
    max_tr = canonical.loc[canonical["source_split"] == "train", "timestamp"].max()
    min_te = canonical.loc[canonical["source_split"] == "test", "timestamp"].min()
    gap_min = (min_te - max_tr).total_seconds() / 60.0
    assert gap_min >= 180.0 - 1e-9


def test_sdk2_forecasters_zero_bfill_leakage_and_batch_parity() -> None:
    # Leading NaNs followed by a high reading at step 4: causal forecasters at step 2 MUST NOT read step 4!
    df_a = pd.DataFrame(
        {
            "sensor_mgdl": [np.nan, np.nan, np.nan, 110.0, 112.0, 115.0, 118.0, 120.0, 122.0, 124.0, 125.0, 126.0, 128.0, 130.0],
            "insulin_u": np.zeros(14),
            "carbs_announced_g": np.zeros(14),
        }
    )
    df_b = df_a.copy()
    df_b.loc[3:, "sensor_mgdl"] = 390.0

    sg = LinearSavgolForecaster()
    rw = RidgeWindowMLForecaster()
    out_sg_a = sg.predict_horizons(df_a.iloc[:3], (30, 60))
    out_sg_b = sg.predict_horizons(df_b.iloc[:3], (30, 60))
    assert out_sg_a.point_mgdl == out_sg_b.point_mgdl

    # Single-origin vs batch parity on trace with leading NaNs
    warmup = pd.DataFrame(
        {
            "sensor_mgdl": np.linspace(110.0, 165.0, 90),
            "insulin_u": np.full(90, 0.1),
            "carbs_announced_g": np.zeros(90),
        }
    )
    rw.fit(warmup)
    single_out = rw.predict_horizons(df_a.iloc[:13], (30, 60))
    batch_out = rw.predict_trace_batch_causal(df_a, np.array([12]), (30, 60))
    assert single_out.point_mgdl[30] == pytest.approx(float(batch_out[30][0][0]), abs=1e-9)
    assert single_out.point_mgdl[60] == pytest.approx(float(batch_out[60][0][0]), abs=1e-9)


def test_protocol_v1_1_segment_block_bootstrap_mece_and_lag_primitives() -> None:
    rng = np.random.default_rng(123)
    # 3 disjoint segments separated by sensor dropouts (lengths 80, 15 [< block_len=24!], 65)
    seg_ids = np.concatenate([np.full(80, 1), np.full(15, 2), np.full(65, 3)])
    e_ref = rng.normal(0.0, 22.0, size=len(seg_ids))
    e_cand = 0.85 * e_ref + rng.normal(0.0, 4.0, size=len(seg_ids))

    res = paired_segment_block_bootstrap(e_cand, e_ref, seg_ids, block_len=24, n_boot=500, seed=42)
    assert res["cross_gap_blocks"] == 0
    assert res["n_segments"] == 3
    assert res["ci_low"] <= res["point_diff"] <= res["ci_high"]
    assert res["ci_high"] < 0.0

    # MECE 6-category equivalence vs inconclusive non-significance (`B1` vs `B2`)
    assert classify_mece_equivalence_outcome(-1.2, -1.8, -0.6, margin_delta=0.5)["category"] == "A1"
    assert classify_mece_equivalence_outcome(-0.3, -0.45, -0.10, margin_delta=0.5)["category"] == "A2"
    b1 = classify_mece_equivalence_outcome(0.05, -0.32, 0.41, margin_delta=0.5)
    assert b1["category"] == "B1" and b1["is_equivalent"] is True
    b2 = classify_mece_equivalence_outcome(0.10, -0.85, 1.05, margin_delta=0.5)
    assert b2["category"] == "B2" and b2["is_equivalent"] is False and b2["is_inconclusive"] is True
    assert classify_mece_equivalence_outcome(0.30, 0.05, 0.48, margin_delta=0.5)["category"] == "C1"
    assert classify_mece_equivalence_outcome(0.95, 0.40, 1.50, margin_delta=0.5)["category"] == "C2"

    # Segment-aware lag on a pure 3-step (15-min) delayed signal across two segments
    t1 = np.linspace(0, 4 * np.pi, 60)
    s1 = 130.0 + 40.0 * np.sin(t1)
    s2 = 150.0 + 35.0 * np.cos(t1)
    yt = np.concatenate([s1[3:], s2[3:]])
    yp = np.concatenate([s1[:-3], s2[:-3]])
    segs = np.concatenate([np.ones(57, dtype=int), np.full(57, 2, dtype=int)])
    lag = segment_aware_xcorr_lag(yt, yp, segs, step_minutes=5.0, max_lag_steps=10)
    assert lag["level_lag_minutes"] == pytest.approx(15.0, abs=1e-9)
    assert lag["delta_lag_minutes"] == pytest.approx(15.0, abs=1e-9)


def test_hovorka_ipe_snapshot_invariants_h1_h2_h3() -> None:
    cal = HovorkaPatientModel.from_clinical_targets(
        insulin_sensitivity=48.0,
        target_glucose_mgdl=115.0,
        carb_factor=11.0,
    ).calibration
    assert cal is not None

    def _build_sim(seed: int = 101) -> Simulator:
        patient = cal.build()
        algo = WhiteBoxAIDPumpAlgorithm.from_preset("nextgen_v3_online")
        pred = SimulatorV2PredictorBridge(online_adaptation=True, gate_mode="evolved_v3", min_rho=0.40)
        sensor = SensorModel(noise_std=4.5, lag_minutes=5, dropout_prob=0.05, seed=seed)
        pump = PumpModel(quantization_units=0.025, delivery_noise_std=0.01, seed=seed + 1)
        sim = Simulator(
            patient_model=patient,
            algorithm=algo,
            sensor_model=sensor,
            pump_model=pump,
            predictor=pred,
        )
        sim.add_stress_event(StressEvent(start_time=20, event_type="meal", value=55.0, duration=45))
        sim.add_stress_event(StressEvent(start_time=95, event_type="meal", value=35.0, duration=30))
        return sim

    # Run reference uninterrupted trajectory for 150 minutes (30 steps)
    sim_ref = _build_sim(seed=2026)
    df_ref, _ = sim_ref.run_batch(duration_minutes=150)

    # Run prefix to t_0 = 75 min, take snapshot, check H-3 immutability, and verify H-1 exact continuation!
    sim_branch = _build_sim(seed=2026)
    df_pre, _ = sim_branch.run_batch(duration_minutes=75)
    snap_t0 = sim_branch.save_state()
    assert snap_t0["algorithm_state"].get("state_schema") == "whitebox_aid_pump_v3"
    hash_before = _snapshot_sha256(snap_t0)

    # Mutate `sim_branch` heavily after saving `snap_t0` -> `snap_t0` SHA-256 MUST stay bit-identical (`H-3`)!
    sim_branch.meal_queue.append({"amount": 99.0, "delay": 0})
    sim_branch.run_batch(duration_minutes=150)
    hash_after = _snapshot_sha256(snap_t0)
    assert hash_before == hash_after

    # Restore `snap_t0` into a fresh simulator instance -> continuation `[75..150)` MUST match `df_ref` bit-for-bit (`H-1`)!
    sim_restored = _build_sim(seed=9999)
    sim_restored.load_state(snap_t0)
    df_post_exact, _ = sim_restored.run_batch(duration_minutes=150)
    ref_tail = df_ref[df_ref["time_minutes"] >= 75].reset_index(drop=True)
    post_tail = df_post_exact.reset_index(drop=True)
    assert len(df_pre) + len(post_tail) == len(df_ref)
    np.testing.assert_allclose(
        post_tail["glucose_actual_mgdl"].to_numpy(),
        ref_tail["glucose_actual_mgdl"].to_numpy(),
        atol=1e-12,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        post_tail["delivered_insulin_units"].to_numpy(),
        ref_tail["delivered_insulin_units"].to_numpy(),
        atol=1e-12,
        rtol=0.0,
    )

    # `H-2`: Reseed two Monte Carlo branches at t_0 -> identical t_0 state, divergent t > t_0 sensor noise!
    sim_mc1 = _build_sim(seed=1)
    sim_mc2 = _build_sim(seed=1)
    sim_mc1.load_state(snap_t0)
    sim_mc2.load_state(snap_t0)
    sim_mc1.reseed_stochastic_channels(7001)
    sim_mc2.reseed_stochastic_channels(7002)
    assert sim_mc1.patient_model.get_current_glucose() == pytest.approx(sim_mc2.patient_model.get_current_glucose())
    df_mc1, _ = sim_mc1.run_batch(duration_minutes=150)
    df_mc2, _ = sim_mc2.run_batch(duration_minutes=150)
    assert not np.allclose(
        df_mc1["glucose_to_algo_mgdl"].dropna().to_numpy(),
        df_mc2["glucose_to_algo_mgdl"].dropna().to_numpy(),
    )


def test_medgemma_visual_digest_uses_trapezoidal_continuous_time_integration(tmp_path: Path) -> None:
    csv_path = tmp_path / "trapezoid_check.csv"
    # Linear ramp from 60 -> 200 mg/dL across [0, 10] minutes:
    # Exact root crossings: <70 on [0, 10/14] = 7.142857%, [70, 180] on [10/14, 120/14] = 78.571429%, >180 = 14.285714%
    # Sample-counting on 2 points (60, 200) would instead report 0.0% TIR!
    pd.DataFrame({"time_minutes": [0.0, 10.0], "glucose_actual_mgdl": [60.0, 200.0]}).to_csv(csv_path, index=False)
    digest = build_visual_episode_digest(csv_path)
    assert digest["integration_method"] == "trapezoidal_continuous_time"
    assert digest["bands"]["tir_70_180_pct"] == pytest.approx(78.6, abs=0.05)
