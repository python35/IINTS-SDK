"""Unit and safety tests for:
1. Pediatric `min_rho = 0.40` + observable `t=0` basal-prior cold-start in `16 B` `CausalTDDAdaptiveExogenousScaler` & `sdk_bridge`.
2. Causal `IINTS v2` Guard (`Guard A` PISA anti-starvation, `Guard B` post-PISA rebound quarantine, `Guard C` PI90 brake) in `WhiteBoxAIDPumpAlgorithm`.
3. Bare-metal MCU UART benchmark collector & ELF32 `.a`/`.rlib` section size auditor (`mcu_uart_collector`).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from iints.api.base_algorithm import AlgorithmInput
from iints.core.algorithms.whitebox_aid_pump import (
    OpenAPSOREF1SMBPumpAlgorithm,
    TrajectoryImpulsePumpAlgorithm,
)
from iints.forecasting.deployment.mcu_uart_collector import (
    audit_compiled_mcu_targets,
    collect_mcu_uart_benchmark,
    parse_mcu_uart_bench_stream,
)
from iints.forecasting.models.bundled_mcu_v2_weights import (
    FROZEN_OHIO_EXO_MEAN,
    FROZEN_OHIO_EXO_STD,
)
from iints.forecasting.models.tdd_adaptive_v2 import CausalTDDAdaptiveExogenousScaler
from iints.forecasting.sdk_bridge import (
    SimulatorV2PredictorBridge,
    V2PediatricAwareSDK2Forecaster,
    resolve_v2_predictor_spec,
)
from iints.sdk2.contracts import AlgorithmSpec
from iints.sdk2.forecasters import create_forecaster


def test_tdd_scaler_default_min_rho_preserves_exact_adult_identity() -> None:
    rng = np.random.default_rng(123)
    x_phys = np.zeros((16, 12, 7), dtype=np.float64)
    x_phys[:, :, 0] = 135.0 + rng.normal(0.0, 4.0, size=(16, 12))
    x_phys[:, :, 1] = 0.8  # Low IOB -> s2_cur < s2_0, testing lower clamp
    x_phys[:, :, 2] = 0.03
    x_phys[:, :, 3] = 5.0
    x_phys[:, :, 4] = 0.2
    sids = np.full(16, "S1", dtype=object)
    ots = np.array([np.datetime64("2026-01-01T08:00:00") + np.timedelta64(5 * i, "m") for i in range(16)])

    sc_default = CausalTDDAdaptiveExogenousScaler(FROZEN_OHIO_EXO_MEAN, FROZEN_OHIO_EXO_STD)
    sc_explicit_1 = CausalTDDAdaptiveExogenousScaler(FROZEN_OHIO_EXO_MEAN, FROZEN_OHIO_EXO_STD, min_rho=1.0)

    out_def, rho_def = sc_default.transform_physical_streams(x_phys, sids, ots)
    out_exp, rho_exp = sc_explicit_1.transform_physical_streams(x_phys, sids, ots)
    assert np.array_equal(out_def, out_exp)
    assert np.all(rho_def == 1.0)
    assert np.array_equal(rho_def, rho_exp)


def test_pediatric_basal_prior_matches_rust_nostd_parity_and_sdk2_registry() -> None:
    sc_ped = CausalTDDAdaptiveExogenousScaler(FROZEN_OHIO_EXO_MEAN, FROZEN_OHIO_EXO_STD, min_rho=0.40)
    s2_ped = sc_ped.initial_s2_from_basal_prior(sc_ped.s2_init, basal_u_hr=0.34, icr_g_u=20.0, min_rho=0.40, max_rho=10.0)
    rho_init = np.sqrt(s2_ped / sc_ped.s2_init)
    # Matches Rust `verify_v2_pediatric_min_rho_and_board_bench_harnesses` (`0.34 / 0.85 = 0.40`, `6.8 / 8.5 = 0.80`)
    assert abs(float(rho_init[0]) - 0.40) < 1e-6
    assert abs(float(rho_init[1]) - 0.40) < 1e-6
    assert abs(float(rho_init[2]) - 0.80) < 1e-6
    assert abs(float(rho_init[3]) - 0.80) < 1e-6

    bridge = resolve_v2_predictor_spec("v2_pediatric_aware_int8")
    assert isinstance(bridge, SimulatorV2PredictorBridge)
    assert bridge.min_rho == pytest.approx(0.40)
    assert bridge.use_basal_tdd_prior is True
    assert bridge.config["clinical_use"] is False
    assert bridge.config["medical_device"] is False

    fc_sdk2 = create_forecaster(AlgorithmSpec(model_id="iints_v2_pediatric_aware_int8"))
    assert isinstance(fc_sdk2, V2PediatricAwareSDK2Forecaster)
    blind = pd.DataFrame(
        {
            "t_min": np.arange(20, dtype=float) * 5.0,
            "minute_of_day": 480.0 + np.arange(20, dtype=float) * 5.0,
            "sensor_mgdl": np.linspace(130.0, 118.0, 20),
            "basal_u": np.full(20, 0.36 * (5.0 / 60.0)),
            "bolus_u": np.zeros(20),
            "carbs_announced_g": np.zeros(20),
        }
    )
    batch = fc_sdk2.predict_trace_batch_causal(blind, np.array([12, 15, 18]), (15, 30, 60))
    assert set(batch.keys()) == {15, 30, 60}
    assert np.all(batch[30][1] <= batch[30][0]) and np.all(batch[30][0] <= batch[30][2])


def test_whitebox_v2_guard_pisa_anti_starvation_and_rebound_quarantine() -> None:
    base_cfg = {"basal_rate_u_per_hr": 0.90, "isf": 45.0, "icr": 10.0, "target_glucose": 110.0}
    pump_std = TrajectoryImpulsePumpAlgorithm(settings={**base_cfg, "v2_guard_enabled": False})
    pump_v2 = TrajectoryImpulsePumpAlgorithm(settings={**base_cfg, "v2_guard_enabled": True})

    # 10 clean nocturnal ticks (~122 mg/dL with natural +/-0.4 drift, avoiding flatline freeze),
    # followed by a -40 mg/dL PISA compression & +40 mg/dL release
    trace_cgm = [122.4, 122.0, 121.7, 122.2, 121.9, 122.3, 121.8, 122.1, 121.9, 122.0, 106.0, 88.0, 82.0, 112.0, 124.0, 123.0]
    std_out = []
    v2_out = []
    for k, g in enumerate(trace_cgm):
        inp = AlgorithmInput(
            current_glucose=g,
            carb_intake=0.0,
            time_step=5.0,
            current_time=float(k * 5),
            basal_rate_u_per_hr=0.90,
            isf=45.0,
            icr=10.0,
        )
        std_out.append(pump_std.predict_insulin(inp))
        v2_out.append(pump_v2.predict_insulin(inp))

    sched_step_u = 0.90 * (5.0 / 60.0)
    # During deep PISA compression (ticks 11-12: 88 -> 82 mg/dL), standard PLGS zeroes basal, while Guard A preserves scheduled basal
    assert std_out[12]["basal_insulin"] == pytest.approx(0.0)
    assert v2_out[12]["mathematical_telemetry"]["iints_v2_guard"]["pisa_compression_active"] is True
    assert v2_out[12]["mathematical_telemetry"]["iints_v2_guard"]["false_plgs_prevented"] is True
    assert v2_out[12]["basal_insulin"] >= sched_step_u - 1e-6
    assert v2_out[12]["correction_bolus"] == pytest.approx(0.0)

    # Upon sudden sensor release (ticks 13-14: 82 -> 112 -> 124 mg/dL), standard controller surges insulin on false velocity/RC,
    # whereas Guard B quarantines rebound boluses and caps basal near scheduled rate!
    rebound_ins_std = std_out[13]["total_insulin_delivered"] + std_out[14]["total_insulin_delivered"]
    rebound_ins_v2 = v2_out[13]["total_insulin_delivered"] + v2_out[14]["total_insulin_delivered"]
    assert (
        v2_out[13]["mathematical_telemetry"]["iints_v2_guard"]["post_pisa_rebound_active"]
        or v2_out[14]["mathematical_telemetry"]["iints_v2_guard"]["post_pisa_rebound_active"]
    )
    assert v2_out[13]["correction_bolus"] == pytest.approx(0.0)
    assert v2_out[14]["correction_bolus"] == pytest.approx(0.0)
    assert rebound_ins_v2 < rebound_ins_std


def test_whitebox_v2_guard_preserves_true_high_iob_plgs_and_true_uam() -> None:
    cfg = {"basal_rate_u_per_hr": 0.90, "isf": 45.0, "icr": 10.0, "target_glucose": 110.0, "v2_guard_enabled": True}
    pump_crash = TrajectoryImpulsePumpAlgorithm(settings=cfg)
    # Simulate true insulin-driven crash with high IOB = 4.8 U down to 72 mg/dL
    crash_cgm = [140.0, 134.0, 127.0, 119.0, 110.0, 100.0, 90.0, 81.0, 72.0]
    last_crash = {}
    for k, g in enumerate(crash_cgm):
        last_crash = pump_crash.predict_insulin(
            AlgorithmInput(current_glucose=g, insulin_on_board=4.8, carb_intake=0.0, time_step=5.0, current_time=float(k * 5))
        )
    assert last_crash["mathematical_telemetry"]["iints_v2_guard"]["pisa_compression_active"] is False
    assert last_crash["total_insulin_delivered"] == pytest.approx(0.0)

    # Simulate smooth true unannounced meal (+4 mg/dL per 5 min with zero prior PISA)
    pump_uam = OpenAPSOREF1SMBPumpAlgorithm(settings=cfg)
    uam_cgm = [112.0] * 6 + [116.0, 121.0, 127.0, 134.0, 142.0, 150.0, 158.0, 166.0]
    last_uam = {}
    for k, g in enumerate(uam_cgm):
        last_uam = pump_uam.predict_insulin(
            AlgorithmInput(current_glucose=g, carb_intake=0.0, time_step=5.0, current_time=float(k * 5))
        )
    assert last_uam["mathematical_telemetry"]["iints_v2_guard"]["post_pisa_rebound_active"] is False
    assert last_uam["total_insulin_delivered"] > 0.90 * (5.0 / 60.0)


def test_mcu_uart_collector_and_elf32_audit() -> None:
    sample_lines = [
        "booting STM32L476RG @ 80 MHz...",
        'IINTS_MCU_BENCH_JSON:{"board":"NUCLEO-L476RG","cpu_mhz":80.0,"variant_id":"iints_v2_pediatric_online_int8","rom_model_bytes":3196,"sram_state_bytes":4140,"cycles_min":31200,"cycles_p50":32000,"cycles_p99":38400,"cycles_max":39200,"max_abs_parity_err_mgdl":0.00012,"parity_pass":true,"non_crossing_pass":true,"clinical_use":false,"medical_device":false}',
    ]
    parsed = parse_mcu_uart_bench_stream(sample_lines)
    assert parsed["status"] == "PHYSICAL_SILICON_VERIFIED"
    assert parsed["n_hardware_verified"] == 1
    rec = parsed["records"][0]
    assert rec["latency_p50_us"] == pytest.approx(400.0)
    assert rec["latency_p99_us"] == pytest.approx(480.0)
    assert rec["clinical_use"] is False

    # Safety gate violation must raise ValueError
    with pytest.raises(ValueError, match="Safety boundary violation"):
        parse_mcu_uart_bench_stream(['IINTS_MCU_BENCH_JSON:{"cycles_p50":100,"clinical_use":true}'])

    mcu_dir = Path(__file__).resolve().parents[2] / "deploy" / "mcu_nostd"
    if (mcu_dir / "target" / "thumbv7em-none-eabihf" / "release" / "libiints_mcu_glucose_int8.a").exists():
        audit = audit_compiled_mcu_targets(mcu_dir)
        assert audit["clinical_use"] is False
        cm4 = audit["targets"]["thumbv7em-none-eabihf"]
        assert cm4["text_bytes"] > 1000
        assert cm4["rodata_bytes"] >= 3196

    live = collect_mcu_uart_benchmark()
    assert live["clinical_use"] is False
    if not live.get("detected_ports"):
        assert live["status"] == "PENDING_PHYSICAL_BOARD_CONNECTION"
        assert live["hardware_verified"] is False
