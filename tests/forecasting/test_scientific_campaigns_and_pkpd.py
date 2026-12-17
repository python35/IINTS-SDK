from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from iints.analysis.glycemic_math import kovatchev_symmetrize
from iints.forecasting import (
    CausalAttentionTCNPredictor,
    CausalConformalCalibrator,
    LagSafeCQRCalibrator,
    PKPDConfig,
    QuantileCQRTCNPredictor,
    TORCH_AVAILABLE,
    WindowSpec,
    build_multivariate_partitioned_windows,
    evaluate_hypo_event_detection,
    evaluate_interval_calibration,
    export_model_for_edge,
    kovatchev_inverse_glucose,
    load_virtual_benchmark_dataset,
    run_scientific_campaign_round,
)
from iints.forecasting.data.ohio_physiological import _compute_subject_causal_pkpd_on_grid


def test_lag_safe_causal_aci_strictly_ignores_unrevealed_future_targets():
    rng = np.random.default_rng(123)
    n_cal, n_eval = 240, 60
    X_cal = rng.normal(135.0, 25.0, size=(n_cal, 12))
    pred_cal = X_cal[:, -1]
    y_cal = pred_cal + rng.normal(0.0, 18.0, size=n_cal)
    t0 = np.datetime64("2026-01-01T00:00:00")
    cal_ots = t0 + np.arange(n_cal) * np.timedelta64(5, "m")
    cal_tts = cal_ots + np.timedelta64(60, "m")
    cal_sids = np.array(["540"] * n_cal, dtype=object)

    cal = CausalConformalCalibrator(method="mondrian_causal_aci", alpha=0.10, min_stratum_samples=20).fit(
        X_cal, y_cal, pred_cal, subject_ids=cal_sids, origin_ts=cal_ots, target_ts=cal_tts
    )

    X_ev = rng.normal(150.0, 30.0, size=(n_eval, 12))
    pred_ev = X_ev[:, -1]
    y_ev_clean = pred_ev + rng.normal(0.0, 22.0, size=n_eval)
    ev_ots = t0 + np.timedelta64(3, "D") + np.arange(n_eval) * np.timedelta64(5, "m")
    # 60-minute forecast horizon -> target at step j is revealed ONLY at step j + 12!
    ev_tts = ev_ots + np.timedelta64(60, "m")
    ev_sids = np.array(["540"] * n_eval, dtype=object)

    lo_a, hi_a = cal.predict_intervals(
        X_ev, pred_ev, y_eval_for_causal_aci=y_ev_clean, subject_ids=ev_sids, origin_ts=ev_ots, target_ts=ev_tts
    )

    # Corrupt all targets from index k_check - 11 onward (whose target_ts > origin_ts[k_check]!)
    k_check = 25
    y_ev_corrupted = y_ev_clean.copy()
    # At step k_check (t = 125m), any forecast made after t = 65m (j >= 14) has target_ts = (5*j + 60)m >= 130m > 125m!
    y_ev_corrupted[14:] = 599.0
    lo_b, hi_b = cal.predict_intervals(
        X_ev, pred_ev, y_eval_for_causal_aci=y_ev_corrupted, subject_ids=ev_sids, origin_ts=ev_ots, target_ts=ev_tts
    )

    # Every interval up to and including k_check=25 MUST be 100% bit-for-bit identical!
    np.testing.assert_array_equal(lo_a[: k_check + 1], lo_b[: k_check + 1])
    np.testing.assert_array_equal(hi_a[: k_check + 1], hi_b[: k_check + 1])
    # Whereas by step 40 (after those corrupted targets HAVE elapsed at t >= 130m), ACI adapts wider!
    assert (hi_b[40] - lo_b[40]) > (hi_a[40] - lo_a[40])


def test_mondrian_hypo_protected_aci_protects_lower_tail_without_lookahead():
    """Verify decoupled two-tail ACI protects right-skewed hypoglycemic drops with zero lookahead."""
    rng = np.random.default_rng(2026)
    n_cal, n_eval = 1200, 1200
    # Simulate euglycemic origins [105..155] with strongly right-skewed meal spikes + occasional insulin crashes
    X_cal = rng.uniform(105.0, 155.0, size=(n_cal, 12))
    pred_cal = X_cal[:, -1]
    skew_cal = rng.exponential(scale=26.0, size=n_cal) - 26.0
    crash_cal = np.where(rng.random(n_cal) < 0.08, -rng.uniform(35.0, 58.0, size=n_cal), 0.0)
    y_cal = np.clip(pred_cal + skew_cal + crash_cal, 38.0, 380.0)

    t0 = np.datetime64("2026-02-01T00:00:00")
    cal_ots = t0 + np.arange(n_cal) * np.timedelta64(5, "m")
    cal_tts = cal_ots + np.timedelta64(90, "m")
    cal_sids = np.array(["559"] * n_cal, dtype=object)

    X_ev = rng.uniform(105.0, 155.0, size=(n_eval, 12))
    pred_ev = X_ev[:, -1]
    skew_ev = rng.exponential(scale=26.0, size=n_eval) - 26.0
    crash_ev = np.where(rng.random(n_eval) < 0.08, -rng.uniform(35.0, 58.0, size=n_eval), 0.0)
    y_ev = np.clip(pred_ev + skew_ev + crash_ev, 38.0, 380.0)
    ev_ots = t0 + np.timedelta64(10, "D") + np.arange(n_eval) * np.timedelta64(5, "m")
    ev_tts = ev_ots + np.timedelta64(90, "m")
    ev_sids = np.array(["559"] * n_eval, dtype=object)

    cal_eq = CausalConformalCalibrator(method="mondrian_causal_aci", alpha=0.10, min_stratum_samples=30).fit(
        X_cal, y_cal, pred_cal, subject_ids=cal_sids, origin_ts=cal_ots, target_ts=cal_tts
    )
    cal_hp = CausalConformalCalibrator(method="mondrian_hypo_protected_aci", alpha=0.10, min_stratum_samples=30).fit(
        X_cal, y_cal, pred_cal, subject_ids=cal_sids, origin_ts=cal_ots, target_ts=cal_tts
    )

    lo_eq, hi_eq = cal_eq.predict_intervals(
        X_ev, pred_ev, y_eval_for_causal_aci=y_ev, subject_ids=ev_sids, origin_ts=ev_ots, target_ts=ev_tts
    )
    lo_hp, hi_hp = cal_hp.predict_intervals(
        X_ev, pred_ev, y_eval_for_causal_aci=y_ev, subject_ids=ev_sids, origin_ts=ev_ots, target_ts=ev_tts
    )

    diag_eq = evaluate_interval_calibration(y_ev, lo_eq, hi_eq, ev_sids, alpha=0.10)
    diag_hp = evaluate_interval_calibration(y_ev, lo_hp, hi_hp, ev_sids, alpha=0.10)

    # Hypo-protected ACI must strictly reduce dangerous lower-tail misses and boost <70 mg/dL coverage!
    assert diag_hp["lower_miss_pct"] < diag_eq["lower_miss_pct"]
    assert diag_hp["hypo_cov_pct"] > diag_eq["hypo_cov_pct"] + 5.0
    assert 87.5 <= diag_hp["pooled_coverage_pct"] <= 92.5

    # Strict zero-lookahead proof for 90m horizon (lag = 18 steps):
    # At step k=30 (t = 150m), any step j >= 13 has target_ts = (5*j + 90)m >= 155m > 150m!
    # Corrupt only points j >= 13 that were not upper-tail misses so upper-tail feedback stays identical.
    y_ev_corrupt = y_ev.copy()
    corrupt_mask = (np.arange(n_eval) >= 13) & (y_ev <= hi_hp)
    y_ev_corrupt[corrupt_mask] = 25.0
    lo_hp_c, hi_hp_c = cal_hp.predict_intervals(
        X_ev, pred_ev, y_eval_for_causal_aci=y_ev_corrupt, subject_ids=ev_sids, origin_ts=ev_ots, target_ts=ev_tts
    )
    np.testing.assert_array_equal(lo_hp[:31], lo_hp_c[:31])
    np.testing.assert_array_equal(hi_hp[:31], hi_hp_c[:31])
    # After those crashes are revealed (k=60), lower bound expands downward (lo_hp_c < lo_hp) while upper bound stays untouched!
    assert lo_hp_c[60] < lo_hp[60]
    np.testing.assert_array_equal(hi_hp, hi_hp_c)


def test_causal_pkpd_convolution_has_zero_future_event_leakage():
    t0 = pd.Timestamp("2026-05-01 08:00:00")
    cgm_ts = (t0 + pd.to_timedelta(np.arange(48) * 5, unit="m")).to_numpy(dtype="datetime64[ns]")
    base_events = {
        "basal": [{"ts": t0 - timedelta(hours=2), "rate_u_hr": 0.9, "split": "train"}],
        "temp_basal": [],
        "bolus": [{"t0": t0 + timedelta(minutes=10), "t1": t0 + timedelta(minutes=10), "dose_u": 4.0, "bwz_carbs_g": 0.0, "split": "train"}],
        "meal": [{"ts": t0 + timedelta(minutes=15), "carbs_g": 50.0, "split": "train"}],
    }
    ch_a = _compute_subject_causal_pkpd_on_grid(cgm_ts, base_events, PKPDConfig())

    # Inject huge future bolus & meal at t0 + 120m (index 24) -> indices 0..23 MUST remain identical!
    future_events = {
        "basal": list(base_events["basal"]),
        "temp_basal": [],
        "bolus": list(base_events["bolus"]) + [{"t0": t0 + timedelta(minutes=120), "t1": t0 + timedelta(minutes=120), "dose_u": 15.0, "bwz_carbs_g": 0.0, "split": "train"}],
        "meal": list(base_events["meal"]) + [{"ts": t0 + timedelta(minutes=120), "carbs_g": 120.0, "split": "train"}],
    }
    ch_b = _compute_subject_causal_pkpd_on_grid(cgm_ts, future_events, PKPDConfig())

    for key in ("iob_units", "insulin_activity", "cob_grams", "carb_ra"):
        np.testing.assert_allclose(ch_a[key][:24], ch_b[key][:24], atol=0.0, rtol=0.0)
    assert ch_b["iob_units"][26] > ch_a["iob_units"][26] + 10.0
    assert ch_b["cob_grams"][26] > ch_a["cob_grams"][26] + 80.0


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch required for CausalAttentionTCNPredictor")
def test_atcn_multivariate_onnx_parity_and_campaign_smoke(tmp_path: Path):
    canonical, _ = load_virtual_benchmark_dataset(n_subjects=2, train_days=3.0, test_days=1.5, seed=9)
    canonical = canonical.copy()
    canonical["iob_units"] = 1.2
    canonical["cob_grams"] = 15.0

    part, _ = build_multivariate_partitioned_windows(
        canonical, ("iob_units", "cob_grams"), WindowSpec.from_intervals(history_minutes=60, prediction_horizon_minutes=30)
    )
    m = CausalAttentionTCNPredictor(channels=12, kovatchev_loss_weight=0.25, max_epochs=2, batch_size=128, seed=11, device="cpu")
    m.fit(part.train_fit.X, part.train_fit.y, part.val.X, part.val.y)

    # Checkpoint round-trip
    restored = CausalAttentionTCNPredictor.from_checkpoint_dict(m.to_checkpoint_dict())
    np.testing.assert_allclose(m.predict(part.test.X[:16]), restored.predict(part.test.X[:16]), atol=1e-6)

    # Edge / ONNX parity for 3-channel multivariate ATCN
    exp = export_model_for_edge(m, tmp_path / "edge", input_length=12, n_channels=3, reference_windows=part.test.X[:16], use_tensorrt_ep=False)
    assert exp["parity"]["passed"] is True
    assert exp["parity"]["max_abs_diff_mgdl"] < 1e-2

    # Smoke-verify all 6 campaign rounds end-to-end on tiny virtual cohort
    for rnd in (
        "round1_conformal_calibration",
        "round2_risk_loss_and_atcn",
        "round3_multivariate_pkpd_ablation",
        "round4_patient_personalization",
        "round5_real_fault_robustness_and_trt_fp16",
        "round6_quantile_cqr_and_hypo_alert",
    ):
        out = run_scientific_campaign_round(
            rnd,  # type: ignore[arg-type]
            tmp_path / rnd,
            dataset="iints_virtual",
            horizons_minutes=(30,),
            seeds=(11,),
            max_epochs=1,
            batch_size=256,
            device="cpu",
            virtual_subjects=2,
        )
        assert out["round"] == rnd


def test_quantile_cqr_non_crossing_kovatchev_inverse_and_lag_safe_cqr(tmp_path: Path):
    """Verify exact Kovatchev bijection, strict non-crossing quantiles, ONNX parity, and Lag-Safe CQR."""
    g_grid = np.linspace(22.0, 550.0, 200)
    np.testing.assert_allclose(kovatchev_inverse_glucose(kovatchev_symmetrize(g_grid)), g_grid, rtol=1e-10, atol=1e-10)

    rng = np.random.default_rng(77)
    X_tr = rng.uniform(55.0, 260.0, size=(320, 12))
    y_tr = np.clip(X_tr[:, -1] + rng.normal(0.0, 24.0, size=320), 30.0, 420.0)
    X_va = rng.uniform(55.0, 260.0, size=(120, 12))
    y_va = np.clip(X_va[:, -1] + rng.normal(0.0, 24.0, size=120), 30.0, 420.0)

    qm = QuantileCQRTCNPredictor(channels=12, max_epochs=3, batch_size=128, seed=19, device="cpu").fit(X_tr, y_tr, X_va, y_va)
    X_adv = rng.uniform(40.0, 380.0, size=(80, 12))
    q_pred = qm.predict_quantiles(X_adv)
    assert q_pred.shape == (80, 7)
    # Non-crossing monotonicity (allowing exact saturation only at physiological clamps 20 or 600)
    assert np.all(np.diff(q_pred, axis=1) >= -1e-9)

    # Exact Jensen concavity theorem: r^{-1}(E[r(Q)]) <= E[Q] for strictly concave Kovatchev r(.)
    kov_pt = qm.predict_kovatchev_bayes_point(X_adv, risk_aversion=1.0)
    q_expected = q_pred @ np.array([0.075, 0.10, 0.20, 0.25, 0.20, 0.10, 0.075])
    assert np.all(kov_pt <= q_expected + 1e-9)
    assert np.all((kov_pt >= q_pred[:, 0] - 1e-6) & (kov_pt <= q_pred[:, -1] + 1e-6))

    # Hypo probability monotonicity: crashing low window must have strictly higher P(G < 70) than high rising window
    low_win = np.linspace(95.0, 62.0, 12)[None, :]
    high_win = np.linspace(150.0, 210.0, 12)[None, :]
    p_lo = qm.predict_hypo_probability(low_win)[0]
    p_hi = qm.predict_hypo_probability(high_win)[0]
    assert p_lo > p_hi
    assert 0.0 <= p_hi <= p_lo <= 1.0

    # Checkpoint + ONNX parity
    restored = QuantileCQRTCNPredictor.from_checkpoint_dict(qm.to_checkpoint_dict())
    np.testing.assert_allclose(qm.predict_quantiles(X_adv[:10]), restored.predict_quantiles(X_adv[:10]), atol=1e-6)
    if TORCH_AVAILABLE:
        exp = export_model_for_edge(qm, tmp_path / "qedge", input_length=12, n_channels=1, reference_windows=X_adv[:12], use_tensorrt_ep=False)
        assert exp["parity"]["passed"] is True
        assert exp["parity"]["max_abs_diff_mgdl"] < 1e-2

    # LagSafeCQRCalibrator zero-lookahead proof across 60m horizon (lag = 12 steps)
    t0 = np.datetime64("2026-03-01T00:00:00")
    cal_ots = t0 + np.arange(len(X_va)) * np.timedelta64(5, "m")
    cal_tts = cal_ots + np.timedelta64(60, "m")
    cal_sids = np.array(["540"] * len(X_va), dtype=object)
    q_va = qm.predict_quantiles(X_va)
    cqr = LagSafeCQRCalibrator(alpha=0.10, lower_alpha_share=0.25).fit(
        q_va[:, 0], q_va[:, 6], y_va, subject_ids=cal_sids, origin_ts=cal_ots, target_ts=cal_tts
    )

    ev_ots = t0 + np.timedelta64(5, "D") + np.arange(len(X_adv)) * np.timedelta64(5, "m")
    ev_tts = ev_ots + np.timedelta64(60, "m")
    ev_sids = np.array(["540"] * len(X_adv), dtype=object)
    y_adv = np.clip(X_adv[:, -1] + rng.normal(0.0, 20.0, size=len(X_adv)), 35.0, 390.0)
    lo1, hi1 = cqr.predict_intervals(
        q_pred[:, 0], q_pred[:, 6], y_eval_for_causal_aci=y_adv, subject_ids=ev_sids, origin_ts=ev_ots, target_ts=ev_tts
    )
    y_adv_corrupt = y_adv.copy()
    y_adv_corrupt[14:] = 22.0  # At k=25 (t=125m), j>=14 has target_ts >= 130m > 125m
    lo2, hi2 = cqr.predict_intervals(
        q_pred[:, 0], q_pred[:, 6], y_eval_for_causal_aci=y_adv_corrupt, subject_ids=ev_sids, origin_ts=ev_ots, target_ts=ev_tts
    )
    np.testing.assert_array_equal(lo1[:26], lo2[:26])
    np.testing.assert_array_equal(hi1[:26], hi2[:26])
    assert lo2[45] < lo1[45]

    # Probabilistic event detection sanity check
    h_ev = evaluate_hypo_event_detection(np.array([55.0, 62.0, 120.0, 180.0, 210.0]), np.array([0.85, 0.72, 0.15, 0.03, 0.01]))
    assert h_ev["auroc"] == 1.0
    assert h_ev["average_precision"] == 1.0
    assert h_ev["brier_skill_score"] > 0.75


def test_mini_glucose_tcn_multihorizon_distillation_int8_and_round7(tmp_path: Path) -> None:
    from iints.forecasting.deployment.onnx_export import TORCH_AVAILABLE, export_model_for_edge
    from iints.forecasting.models.mini_tcn import MiniGlucoseTCNPredictor
    from iints.forecasting.research_campaigns import run_scientific_campaign_round

    rng = np.random.default_rng(123)
    X_tr = rng.uniform(60.0, 240.0, size=(200, 12, 7))
    X_tr[:, :, 1:] = rng.normal(0.0, 1.0, size=(200, 12, 6))
    Y_tr = np.column_stack(
        [
            np.clip(X_tr[:, -1, 0] + rng.normal(0.0, 8.0 + 5.0 * i, size=200), 30.0, 400.0)
            for i in range(4)
        ]
    )
    X_va = rng.uniform(60.0, 240.0, size=(80, 12, 7))
    X_va[:, :, 1:] = rng.normal(0.0, 1.0, size=(80, 12, 6))
    Y_va = np.column_stack(
        [
            np.clip(X_va[:, -1, 0] + rng.normal(0.0, 8.0 + 5.0 * i, size=80), 30.0, 400.0)
            for i in range(4)
        ]
    )

    nano = MiniGlucoseTCNPredictor(channels=8, depthwise_separable=True, max_epochs=3, batch_size=64, seed=11, device="cpu").fit(X_tr, Y_tr, X_va, Y_va)
    micro = MiniGlucoseTCNPredictor(channels=12, depthwise_separable=True, max_epochs=3, batch_size=64, seed=11, device="cpu").fit(X_tr, Y_tr, X_va, Y_va)
    assert nano.count_parameters() == 868
    assert micro.count_parameters() == 1484
    assert nano.storage_footprint_bytes()["int8_bytes"] < 1300
    assert micro.storage_footprint_bytes()["int8_bytes"] < 2100

    q_torch = micro.predict_trajectory_quantiles(X_va)
    assert q_torch.shape == (80, 4, 3)
    assert np.all(np.diff(q_torch, axis=2) >= -1e-9)

    micro_np = MiniGlucoseTCNPredictor.from_checkpoint_dict(micro.to_checkpoint_dict())
    micro_np.requested_backend = "numpy"
    q_numpy = micro_np.predict_trajectory_quantiles(X_va)
    np.testing.assert_allclose(q_torch, q_numpy, atol=2e-4)

    q_int8 = micro.quantize_int8()
    assert q_int8.is_int8_quantized is True
    assert np.mean(np.abs(q_int8.predict(X_va) - micro.predict(X_va))) < 1.5

    pers = micro.personalize_head_only(X_tr[:60], Y_tr[:60], X_va[:30], Y_va[:30], max_epochs=15)
    assert pers.weights is not None and micro.weights is not None
    np.testing.assert_array_equal(pers.weights["stem_w"], micro.weights["stem_w"])

    if TORCH_AVAILABLE:
        exp = export_model_for_edge(micro, tmp_path / "mini_edge", input_length=12, n_channels=7, reference_windows=X_va[:10], use_tensorrt_ep=False)
        assert exp["parity"]["passed"] is True

    res7 = run_scientific_campaign_round(
        "round7_mini_neural_pareto_distillation",
        tmp_path / "r7_out",
        dataset="iints_virtual",
        horizons_minutes=(15, 30, 60, 90),
        seeds=(42, 59),
        max_epochs=2,
        batch_size=128,
        device="cpu",
        virtual_subjects=4,
    )
    assert len(res7["pareto_summary"]) == 9 * 4
    assert len(res7["cross_cohort_summary"]) == 5 * 4
    assert (tmp_path / "r7_out" / "round7_pareto_distillation_summary.csv").is_file()
    assert (tmp_path / "r7_out" / "round7_cross_cohort_2018_to_2020.csv").is_file()


def test_round8_fault_hardened_int8_and_mcu_export(tmp_path: Path) -> None:
    from iints.forecasting.deployment.mcu_export import export_mini_tcn_to_mcu
    from iints.forecasting.evaluation.robustness import EXTENDED_MCU_ROBUSTNESS_CONDITIONS, perturb_windows
    from iints.forecasting.models.mini_tcn import MiniGlucoseTCNPredictor
    from iints.forecasting.research_campaigns import run_scientific_campaign_round

    assert len(EXTENDED_MCU_ROBUSTNESS_CONDITIONS) == 12
    pisa_specs = [c for c in EXTENDED_MCU_ROBUSTNESS_CONDITIONS if c.family == "compression_pisa"]
    assert len(pisa_specs) == 2

    rng = np.random.default_rng(314)
    X_clean = np.full((32, 12, 7), 150.0, dtype=np.float64)
    X_clean[:, :, 1:] = rng.normal(0.0, 1.0, size=(32, 12, 6))
    X_pisa, _ = perturb_windows(X_clean, pisa_specs[0], seed=17)
    # PISA compression dip lowers final CGM samples while preserving exogenous PK/PD channels exactly
    assert float(np.mean(X_pisa[:, -1, 0])) < float(np.mean(X_clean[:, -1, 0])) - 15.0
    np.testing.assert_array_equal(X_pisa[:, :, 1:], X_clean[:, :, 1:])

    Y_tr = np.column_stack([X_clean[:, -1, 0] + rng.normal(0.0, 10.0, size=32) for _ in range(4)])
    micro = MiniGlucoseTCNPredictor(channels=12, depthwise_separable=True, max_epochs=2, batch_size=16, seed=7, device="cpu").fit(
        X_clean, Y_tr
    ).quantize_int8()
    nano = MiniGlucoseTCNPredictor(channels=8, depthwise_separable=True, max_epochs=2, batch_size=16, seed=7, device="cpu").fit(
        X_clean, Y_tr
    ).quantize_int8()

    man_micro = export_mini_tcn_to_mcu(micro, tmp_path / "mcu", prefix="micro_test", reference_windows=X_clean[:4], standalone_rust_crate_root=True)
    man_nano = export_mini_tcn_to_mcu(nano, tmp_path / "mcu", prefix="nano_test", reference_windows=X_clean[:4], standalone_rust_crate_root=True)
    assert man_micro["total_int8_rom_bytes"] == 1964
    assert man_nano["total_int8_rom_bytes"] == 1216
    assert man_micro["clinical_use"] is False
    assert "#![no_std]" in Path(man_micro["rust_nostd_path"]).read_text(encoding="utf-8")
    assert "MICRO_TEST_CLINICAL_USE 0" in Path(man_micro["c99_header_path"]).read_text(encoding="utf-8")

    res8 = run_scientific_campaign_round(
        "round8_fault_hardened_int8_mcu",
        tmp_path / "r8_out",
        dataset="iints_virtual",
        horizons_minutes=(15, 30, 60, 90),
        seeds=(42,),
        max_epochs=2,
        batch_size=128,
        device="cpu",
        virtual_subjects=4,
    )
    assert len(res8["fault_summary"]) == 12 * 4 * 5
    assert len(res8["mcu_benchmarks"]) == 3
    assert (tmp_path / "r8_out" / "round8_fault_hardened_summary.csv").is_file()
    assert (tmp_path / "r8_out" / "round8_mcu_c99_rust_benchmark.csv").is_file()


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch required for DualHeadSharedMiniTCN")
def test_round9_physics_gate_episode_replay_and_streaming_lookahead(tmp_path: Path) -> None:
    from iints.forecasting.evaluation.episode_replay import (
        evaluate_episode_alarm_stream,
        extract_hypoglycemia_episodes,
    )
    from iints.forecasting.evaluation.robustness import PerturbationSpec, perturb_windows
    from iints.forecasting.models.mini_tcn import MiniGlucoseTCNPredictor
    from iints.forecasting.models.physics_gate_tcn import (
        CausalPhysicsInnovationGate,
        DualHeadSharedMiniTCN,
        LagSafeStreamingPersonalizer,
        PhysicsGatedSpecialistPair,
    )
    from iints.forecasting.research_campaigns import run_scientific_campaign_round

    rng = np.random.default_rng(909)
    t_grid = np.arange(12, dtype=np.float64)
    # Smooth physiological trajectories for clean calibration
    slopes = rng.normal(0.0, 1.4, size=(120, 1))
    base_g = rng.uniform(95.0, 190.0, size=(120, 1))
    X_clean = np.zeros((120, 12, 7), dtype=np.float64)
    X_clean[:, :, 0] = np.clip(base_g + slopes * t_grid[None, :] + rng.normal(0.0, 1.2, size=(120, 12)), 55.0, 320.0)
    X_clean[:, :, 1:] = rng.normal(0.0, 0.5, size=(120, 12, 6))

    gate = CausalPhysicsInnovationGate(clean_quantile_target=0.985).fit(X_clean)
    g_clean = gate.compute_gate(X_clean)["gate"]
    assert float(np.mean(g_clean >= 0.50)) <= 0.05

    X_pisa, _ = perturb_windows(X_clean, PerturbationSpec("p40", "compression_pisa", 40.0, "degraded"), seed=5)
    X_drop30, _ = perturb_windows(X_clean, PerturbationSpec("d30", "dropout_locf", 30.0, "locf_imputed"), seed=5)
    X_noise15, _ = perturb_windows(X_clean, PerturbationSpec("n15", "sensor_noise", 15.0, "degraded"), seed=5)
    assert float(np.mean(gate.compute_gate(X_pisa)["gate"])) > 0.75
    assert float(np.mean(gate.compute_gate(X_drop30)["gate"])) > 0.95
    assert float(np.mean(gate.compute_gate(X_noise15)["gate"])) > 0.55

    # DualHeadSharedMiniTCN & PhysicsGatedSpecialistPair non-crossing + lazy clean equivalence
    Y_clean = np.column_stack([np.clip(X_clean[:, -1, 0] + rng.normal(0.0, 8.0 + 3.0 * i, size=120), 40.0, 350.0) for i in range(4)])
    dh = DualHeadSharedMiniTCN(channels=12, max_epochs=2, batch_size=32, seed=19, device="cpu").fit(
        X_clean[:80], Y_clean[:80], X_pisa[:80], Y_clean[:80], X_clean[80:], Y_clean[80:]
    ).quantize_int8()
    assert dh.count_parameters() == 1784
    assert dh.storage_footprint_bytes()["int8_bytes"] == 2316
    q_dh = dh.predict_trajectory_quantiles(X_pisa[:20])
    assert q_dh.shape == (20, 4, 3)
    assert np.all(np.diff(q_dh, axis=2) >= -1e-9)

    m_clean = MiniGlucoseTCNPredictor(channels=12, depthwise_separable=True, max_epochs=2, batch_size=32, seed=19, device="cpu").fit(
        X_clean[:80], Y_clean[:80]
    ).quantize_int8()
    m_fault = MiniGlucoseTCNPredictor(channels=8, depthwise_separable=True, max_epochs=2, batch_size=32, seed=23, device="cpu").fit(
        X_pisa[:80], Y_clean[:80]
    ).quantize_int8()
    pair = PhysicsGatedSpecialistPair(m_clean, m_fault, gate)
    assert pair.storage_footprint_bytes()["int8_bytes"] == 1964 + 1216 + 16
    q_pair_clean, diag_c = pair.predict_trajectory_quantiles_with_diagnostics(X_clean[80:100])
    zero_mask = diag_c["gate"] == 0.0
    if np.any(zero_mask):
        np.testing.assert_allclose(q_pair_clean[zero_mask], m_clean.predict_trajectory_quantiles(X_clean[80:100])[zero_mask], atol=1e-12)

    # Strict Zero-Lookahead Proof on LagSafeStreamingPersonalizer
    n_s = 40
    t0 = np.datetime64("2026-01-01T00:00:00", "ns")
    ots = t0 + np.arange(n_s) * np.timedelta64(5, "m")
    tts_by_h = {h: ots + np.timedelta64(h, "m") for h in (15, 30, 60, 90)}
    sp = LagSafeStreamingPersonalizer(m_clean, [2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0])
    assert sp.sram_mutable_bytes() == 1232

    res_a = sp.replay_subject_stream(X_clean[:n_s], Y_clean[:n_s], ots, tts_by_h)
    Y_corrupt = Y_clean[:n_s].copy()
    # At step k=14 (t=70m), any row j>=12 has earliest horizon (+15m) target_ts >= 60+15 = 75m > 70m!
    Y_corrupt[12:] = 590.0
    res_b = sp.replay_subject_stream(X_clean[:n_s], Y_corrupt, ots, tts_by_h)
    np.testing.assert_array_equal(res_a["quantiles_mgdl"][:15], res_b["quantiles_mgdl"][:15])
    np.testing.assert_array_equal(res_a["lower_90"][:15], res_b["lower_90"][:15])
    np.testing.assert_array_equal(res_a["upper_90"][:15], res_b["upper_90"][:15])
    assert not np.allclose(res_a["quantiles_mgdl"][30:], res_b["quantiles_mgdl"][30:])

    # Episode extraction & refractory alarm replay sanity check
    ep_ots = t0 + np.arange(30) * np.timedelta64(5, "m")
    ep_sids = np.array(["570"] * 30, dtype=object)
    ep_g = np.full(30, 110.0, dtype=np.float64)
    ep_g[10:15] = [66.0, 58.0, 51.0, 56.0, 64.0]  # Level 2 episode starting at k=10 (`t=50m`)
    eps = extract_hypoglycemia_episodes(ep_sids, ep_ots, ep_g)
    assert len(eps) == 1 and eps[0].is_level2_lt54 is True and eps[0].pre_emptable is True
    scores = np.zeros(30, dtype=np.float64)
    scores[5] = 0.85  # Pre-emptive warning at k=5 (`t=25m` -> 25 min lead time!)
    ep_eval = evaluate_episode_alarm_stream(ep_sids, ep_ots, ep_g, ep_g, scores, alarm_threshold=0.50)
    assert ep_eval["episode_recall_lt70_pct"] == 100.0
    assert ep_eval["median_lead_time_min"] == 25.0
    assert ep_eval["false_alarms_per_day"] == 0.0

    # End-to-end Round 9 campaign smoke run
    res9 = run_scientific_campaign_round(
        "round9_dual_head_physics_gate_and_episode_replay",
        tmp_path / "r9_out",
        dataset="iints_virtual",
        horizons_minutes=(15, 30, 60, 90),
        seeds=(42,),
        max_epochs=2,
        batch_size=128,
        device="cpu",
        virtual_subjects=4,
    )
    assert len(res9["dual_head_fault_pareto"]) == 12 * 4 * 8
    assert len(res9["episode_alarm_replay"]) == 2 * 2 * 8
    assert len(res9["streaming_online_summary"]) == 4 * 4
    assert (tmp_path / "r9_out" / "round9_dual_head_fault_pareto.csv").is_file()
    assert (tmp_path / "r9_out" / "round9_episode_alarm_replay.csv").is_file()
    assert (tmp_path / "r9_out" / "round9_streaming_online_2018_to_2020.csv").is_file()


