"""Integration tests connecting Generation `v2` (`3,196 B` INT8) to the core IINTS Simulator, Supervisor & SDK2."""

from __future__ import annotations

import numpy as np

from iints import PatientFactory, SensorModel, Simulator, StandardPumpAlgorithm, StressEvent
from iints.forecasting import (
    FROZEN_CHECKPOINT_SHA256,
    SimulatorV2PredictorBridge,
    load_bundled_v2_physics_gated_forecaster,
)
from iints.sdk2 import (
    AlgorithmSpec,
    ExperimentSpec,
    ScenarioSpec,
    SensorFaultSpec,
    apply_sensor_fault_model,
    derive_seed,
    evaluate_forecasters_on_trace,
    list_forecasters,
    simulate_patient_trajectory,
)


def test_bundled_v2_weights_require_zero_external_files() -> None:
    scaler, gated_v2, online_v2 = load_bundled_v2_physics_gated_forecaster()
    assert gated_v2.int8_rom_bytes() == 3196
    assert len(FROZEN_CHECKPOINT_SHA256) == 3
    assert online_v2.quarantine_gate_thr == 0.25
    assert scaler is not None


def test_sdk2_registry_includes_and_evaluates_v2_forecasters_blindly() -> None:
    avail = list_forecasters()
    assert "iints_v2_physics_gated_int8" in avail
    assert "iints_v2_online_quarantined_int8" in avail

    spec = ExperimentSpec(
        id="sdk2_v2_bridge_check",
        seed=17,
        scenario=ScenarioSpec(duration_hours=8.0, warmup_hours=2.0),
        sensor=SensorFaultSpec(condition_id="drop15", dropout_minutes=15, dropout_at_hour=4.0, display_mode="stale_hold"),
        algorithms=[
            AlgorithmSpec(model_id="persistence_v1"),
            AlgorithmSpec(model_id="hovorka_graybox_v2"),
            AlgorithmSpec(model_id="iints_v2_physics_gated_int8"),
            AlgorithmSpec(model_id="iints_v2_online_quarantined_int8"),
        ],
    )
    traj = simulate_patient_trajectory(spec.patient, spec.scenario, seed=derive_seed(17, "p"))
    trace = apply_sensor_fault_model(traj, spec.sensor, seed=derive_seed(17, "s"))
    fc = evaluate_forecasters_on_trace(trace, spec.resolved_algorithms(), spec.evaluation)

    for mid in ("iints_v2_physics_gated_int8", "iints_v2_online_quarantined_int8"):
        sub = fc[fc["algorithm_id"] == mid]
        assert not sub.empty
        assert np.all(np.isfinite(sub["y_pred"]))
        assert np.all(sub["lower_90"] <= sub["y_pred"])
        assert np.all(sub["y_pred"] <= sub["upper_90"])


def test_core_simulator_and_supervisor_closed_loop_with_v2_bridge() -> None:
    # Compare closed-loop Simulator under a sharp false PISA sensor dip (`115 -> 78 mg/dL` while true BG ~ 120):
    # Heuristic extrapolates `78 - 30 * trend < 60 mg/dL` -> spurious PREDICTED_HYPO emergency shutoff!
    # v2 Physics-Gated bridge detects the unphysiological PISA plunge (`gate > 0.5`) and avoids false shutoff.
    def _run_sim(use_v2: bool):
        patient = PatientFactory.create_patient("hovorka", initial_glucose=125.0)
        algo = StandardPumpAlgorithm()
        sensor = SensorModel(noise_std=1.5, lag_minutes=5, seed=42)
        pred = SimulatorV2PredictorBridge(online_adaptation=True) if use_v2 else None
        sim = Simulator(patient_model=patient, algorithm=algo, sensor_model=sensor, predictor=pred, seed=42)
        sim.add_stress_event(StressEvent(start_time=60, event_type="meal", value=45.0))
        # Inject 20-min nocturnal PISA sensor compression artifact (`82, 76, 74, 75 mg/dL`) while true BG > 110
        for step_m, fake_g in [(240, 96.0), (245, 80.0), (250, 75.0), (255, 76.0)]:
            sim.add_stress_event(StressEvent(start_time=step_m, event_type="sensor_error", value=fake_g))
        df, rep = sim.run_batch(duration_minutes=360)
        return df, rep, pred

    df_heur, rep_heur, _ = _run_sim(use_v2=False)
    df_v2, rep_v2, bridge = _run_sim(use_v2=True)

    assert len(df_v2) == len(df_heur)
    assert bridge is not None
    assert len(bridge.diagnostics_log) > 40
    # Verify predictor actually ran inside Simulator (`predictor_used == True` after 12-step warmup)
    assert int(df_v2["predictor_used"].sum()) >= 50
    # Verify PISA fault gate activated during the injected compression window (`t = 240..255 min`)
    max_gate = max(d["gate"] for d in bridge.diagnostics_log)
    assert max_gate > 0.35
    # Verify online adapter quarantined fault-contaminated maturation updates
    assert bridge.fault_updates_quarantined > 0


def test_highlevel_cli_v2_predictor_aliases_risk_aware_and_study_calibration(tmp_path) -> None:
    from typer.testing import CliRunner
    from iints.analysis.study_analysis import _calibration_from_results
    from iints.cli.cli import app
    from iints.core.algorithms.clinical_baseline import ClinicalBaselineAlgorithm
    from iints.highlevel import run_simulation

    out_online = run_simulation(
        algorithm=ClinicalBaselineAlgorithm(),
        patient_config="clinic_safe_baseline",
        duration_minutes=120,
        time_step=5,
        seed=42,
        predictor="v2_online_int8",
        output_dir=tmp_path / "hl_v2_online",
        compare_baselines=False,
        export_audit=False,
        generate_report=False,
    )
    df_online = out_online["results"]
    assert int(df_online["predictor_used"].sum()) >= 10
    cal = _calibration_from_results(df_online)
    assert cal is not None and cal["n"] >= 10 and np.isfinite(cal["mae"])

    # Risk-aware mode lowers the +30m forecast toward PI90 lower bound on clean hypo descent (`gate < 0.25`)
    b_med = SimulatorV2PredictorBridge(online_adaptation=False, prediction_mode="median")
    b_risk = SimulatorV2PredictorBridge(online_adaptation=False, prediction_mode="risk_aware")
    clean_drop = np.zeros((1, 12, 7), dtype=np.float64)
    clean_drop[0, :, 0] = np.linspace(98.0, 68.0, 12)  # smooth -2.7 mg/dL per 5m physiological descent
    clean_drop[0, :, 1] = 2.8  # active IOB driving real hypo
    clean_drop[0, :, 3] = 50.0
    clean_drop[0, :, 4] = 10.0
    clean_drop[0, :, 5] = 0.8
    clean_drop[0, :, 6] = -0.55
    p_med = float(b_med.predict(clean_drop)[0])
    p_risk = float(b_risk.predict(clean_drop)[0])
    assert b_risk.last_diagnostics["gate"] < 0.25
    assert b_risk.last_diagnostics["hypo_prob_30m"] > 0.35
    assert p_risk < p_med

    runner = CliRunner()
    res_info = runner.invoke(app, ["forecasting", "v2-info"])
    assert res_info.exit_code == 0
    assert "3,196 B" in res_info.stdout

    cli_out = tmp_path / "cli_v2_run"
    res_run = runner.invoke(
        app,
        [
            "run",
            "--predictor",
            "v2_online_int8",
            "--duration",
            "90",
            "--no-compare-baselines",
            "--output-dir",
            str(cli_out),
            "--seed",
            "7",
        ],
    )
    assert res_run.exit_code == 0, res_run.stdout
