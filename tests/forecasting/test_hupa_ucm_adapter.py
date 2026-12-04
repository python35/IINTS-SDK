"""Adversarial causality, anti-interpolation-leakage, and unit conversion tests for `hupa_ucm_adapter`."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from iints.forecasting.data.hupa_ucm_adapter import (
    extract_hupa_ucm_multihorizon_eval_bundle,
    load_hupa_ucm_multivariate_dataset,
)


def _write_synthetic_hupa_csv(
    path: Path,
    anchors_15m: list[float],
    *,
    basal_5m: float = 0.10,
    bolus_at_step: dict[int, float] | None = None,
    carb_at_step: dict[int, float] | None = None,
    inject_bridge_at_anchor: tuple[int, int] | None = None,
) -> None:
    """Create a semicolon-delimited HUPA-style 5-min CSV interpolated from 15-min FreeStyle anchors."""
    bol_map = bolus_at_step or {}
    carb_map = carb_at_step or {}
    n_5m = (len(anchors_15m) - 1) * 3 + 1
    g_5m = np.zeros(n_5m, dtype=float)
    for k in range(len(anchors_15m) - 1):
        a0 = anchors_15m[k]
        a1 = anchors_15m[k + 1]
        g_5m[3 * k] = a0
        g_5m[3 * k + 1] = a0 + (a1 - a0) / 3.0
        g_5m[3 * k + 2] = a0 + 2.0 * (a1 - a0) / 3.0
    g_5m[-1] = anchors_15m[-1]

    if inject_bridge_at_anchor is not None:
        i0, i1 = inject_bridge_at_anchor
        s0, s1 = 3 * i0, 3 * i1
        g_5m[s0 : s1 + 1] = np.linspace(g_5m[s0], g_5m[s1], s1 - s0 + 1)

    t0 = pd.Timestamp("2020-01-16T08:00:00")
    lines = ["time;glucose;calories;heart_rate;steps;basal_rate;bolus_volume_delivered;carb_input"]
    for s in range(n_5m):
        ts_s = (t0 + timedelta(minutes=5 * s)).strftime("%Y-%m-%dT%H:%M:%S")
        bu = bol_map.get(s, 0.0)
        ci = carb_map.get(s, 0.0)
        lines.append(f"{ts_s};{g_5m[s]:.6f};5.0;72.0;10.0;{basal_5m:.8f};{bu:.2f};{ci:.2f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_hupa_anchor_guard_blocks_interpolated_origins_and_synthetic_bridges(tmp_path: Path) -> None:
    # 30 FreeStyle 15-min anchors = 7.25 hours
    rng = np.random.default_rng(123)
    anchors = np.round(130.0 + np.cumsum(rng.normal(0.0, 6.0, size=32))).tolist()
    # Inject a 90-minute (6-anchor = 18 five-min steps) straight-line BGM bridge between anchors 16..22
    csv_f = tmp_path / "HUPA0003P.csv"
    _write_synthetic_hupa_csv(
        csv_f,
        anchors,
        basal_5m=0.10,  # 1.20 U/hr
        bolus_at_step={6: 4.0},
        carb_at_step={6: 3.5},  # 3.5 Spanish raciones -> 35.0 grams!
        inject_bridge_at_anchor=(16, 22),
    )

    canon, quality, reps = load_hupa_ucm_multivariate_dataset(tmp_path)
    assert quality.is_synthetic is False
    assert len(reps) == 1
    rep = reps[0]
    assert rep.carb_unit_mode == "spanish_raciones_x10g"
    assert abs(rep.total_carbs_grams - 35.0) < 1e-6
    assert rep.synthetic_bridge_rows_rejected >= 9  # interior bridge rows rejected!

    exo_mean = [2.4, 0.1, 10.0, 0.6, 0.0, 0.0]
    exo_std = [3.7, 0.15, 19.2, 1.0, 0.7, 0.7]
    bundle = extract_hupa_ucm_multihorizon_eval_bundle(canon, exo_mean, exo_std)
    assert len(bundle["X"]) > 0

    # Every single origin AND target must fall strictly on minute % 15 == 0!
    ots_pd = pd.DatetimeIndex(bundle["origin_ts"])
    assert np.all((ots_pd.minute % 15) == 0), "Off-anchor (:05/:10) lookahead origin leaked!"
    for h, tts in bundle["target_ts_by_h"].items():
        tts_pd = pd.DatetimeIndex(tts)
        assert np.all((tts_pd.minute % 15) == 0), f"Off-anchor target leaked at +{h}m!"


def test_hupa_strict_zero_future_lookahead_under_adversarial_mutation(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    dir_b.mkdir()

    anchors_a = [120.0, 124.0, 119.0, 125.0, 131.0, 128.0, 122.0, 118.0, 115.0, 121.0, 129.0, 134.0, 130.0, 126.0, 122.0, 119.0]
    # Mutate all future anchors strictly after anchor index 6 (`t_0 = 09:30:00`, step 18)!
    anchors_b = anchors_a[:7] + [480.0, 510.0, 495.0, 520.0, 540.0, 505.0, 530.0, 545.0, 560.0]

    _write_synthetic_hupa_csv(dir_a / "HUPA0002P.csv", anchors_a, bolus_at_step={3: 2.5}, carb_at_step={3: 45.0})
    _write_synthetic_hupa_csv(
        dir_b / "HUPA0002P.csv",
        anchors_b,
        bolus_at_step={3: 2.5, 19: 25.0},
        carb_at_step={3: 45.0, 19: 250.0},
    )

    ca, _, ra = load_hupa_ucm_multivariate_dataset(dir_a)
    cb, _, rb = load_hupa_ucm_multivariate_dataset(dir_b)
    # HUPA0002P is a Roche direct-grams pump (`45.0 g`, not `450.0 g`)
    assert abs(ra[0].total_carbs_grams - 45.0) < 1e-6

    exo_mean = [2.4, 0.1, 10.0, 0.6, 0.0, 0.0]
    exo_std = [3.7, 0.15, 19.2, 1.0, 0.7, 0.7]
    ba = extract_hupa_ucm_multihorizon_eval_bundle(ca, exo_mean, exo_std)
    bb = extract_hupa_ucm_multihorizon_eval_bundle(cb, exo_mean, exo_std)

    cutoff_ts = np.datetime64("2020-01-16T09:30:00")
    ma = ba["origin_ts"] <= cutoff_ts
    mb = bb["origin_ts"] <= cutoff_ts
    assert int(np.sum(ma)) == int(np.sum(mb)) >= 1
    np.testing.assert_allclose(ba["X"][ma], bb["X"][mb], rtol=0.0, atol=1e-12)
