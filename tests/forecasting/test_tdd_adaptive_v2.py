"""Unit & adversarial causality tests for Generation v2 (`tdd_adaptive_v2`)."""

from __future__ import annotations

import numpy as np

from iints.forecasting.models.bundled_mcu_v2_weights import load_bundled_v2_physics_gated_forecaster
from iints.forecasting.models.tdd_adaptive_v2 import (
    CausalTDDAdaptiveExogenousScaler,
    FaultSafeOnlineStreamingV2,
)


def test_causal_tdd_scaler_zero_lookahead_and_homothetic_compression() -> None:
    exo_mean = [2.40021999, 0.107033114, 10.0105195, 0.609199413, -0.0135827563, 0.0217431567]
    exo_std = [3.69552397, 0.148188838, 19.2100968, 1.03897184, 0.699513128, 0.714159735]
    sc = CausalTDDAdaptiveExogenousScaler(exo_mean, exo_std)

    n = 600
    X_phys = np.zeros((n, 12, 7), dtype=np.float64)
    X_phys[:, :, 0] = 140.0
    # Simulate a high-TDD patient (`35 U` IOB — would be z = +8.8 in v1!)
    X_phys[:, :, 1] = 35.0
    X_phys[:, :, 2] = 1.2
    sids = np.array(["P_HIGH"] * n, dtype=object)
    ots = np.datetime64("2025-01-01T00:00:00") + np.arange(n) * np.timedelta64(5, "m")

    x_a, rho_a = sc.transform_physical_streams(X_phys, sids, ots)
    # Every z-score is bounded strictly within [-4.5, +4.5] and adapts downward over time
    assert float(np.max(np.abs(x_a[:, :, 1:5]))) <= 4.5 + 1e-9
    assert rho_a[-1, 0] > 4.0

    # Adversarial future mutation after step 200 must leave steps 0..200 bit-for-bit identical!
    X_mut = X_phys.copy()
    X_mut[201:, :, 1] = 500.0
    x_b, rho_b = sc.transform_physical_streams(X_mut, sids, ots)
    np.testing.assert_allclose(x_a[:201], x_b[:201], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(rho_a[:201], rho_b[:201], rtol=0.0, atol=1e-12)


def test_v2_gated_and_quarantined_online_streaming_safety() -> None:
    _scaler, v2, _online = load_bundled_v2_physics_gated_forecaster()
    assert v2.int8_rom_bytes() == 3196

    # Build 60-step stream with a severe -38 mg/dL PISA plunge at step 40
    n = 60
    X = np.zeros((n, 12, 7), dtype=np.float64)
    for i in range(n):
        X[i, :, 0] = 125.0 + 0.5 * np.arange(12)
    X[40, 8:, 0] -= np.array([10.0, 24.0, 34.0, 38.0])

    out = v2.predict_standardized(X)
    assert out["diagnostics"]["gate"][0] == 0.0
    assert out["diagnostics"]["gate"][40] > 0.85
    assert np.all(out["quantiles_mgdl"][:, :, 0] < out["quantiles_mgdl"][:, :, 1])
    assert np.all(out["quantiles_mgdl"][:, :, 1] < out["quantiles_mgdl"][:, :, 2])

    sids = np.array(["S1"] * n, dtype=object)
    ots = np.datetime64("2025-02-01T00:00:00") + np.arange(n) * np.timedelta64(5, "m")
    tts = {h: ots + np.timedelta64(h, "m") for h in (15, 30, 60, 90)}
    streamer = FaultSafeOnlineStreamingV2(v2)
    res_s = streamer.replay_cohort_streams(X, sids, ots, tts)
    assert res_s["fault_updates_quarantined"] >= 1
    assert np.all(res_s["lower_90"] <= res_s["quantiles_mgdl"][:, :, 1])
    assert np.all(res_s["quantiles_mgdl"][:, :, 1] <= res_s["upper_90"])
