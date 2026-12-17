"""Comprehensive unit & integration tests for `iints.interop`, CLI, Studio, and Tauri Bridge."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from iints.cli.cli import app
from iints.core.algorithms.standard_pump_algo import StandardPumpAlgorithm
from iints.core.algorithms.whitebox_aid_pump import TrajectoryImpulsePumpAlgorithm
from iints.forecasting.sdk_bridge import SimulatorV2PredictorBridge
from iints.highlevel import run_simulation
from iints.interop import (
    GYMNASIUM_AVAILABLE,
    CalibratedClinicalReplayTwin,
    IINTSClosedLoopGymEnv,
    OpenAPSOref1WireBridgeAlgorithm,
    build_uva_padova_sdk2_cohort,
    compute_openaps_oref1_suggested,
    dataframe_to_nightscout_bundle,
    is_simglucose_available,
    list_external_couplings,
    list_uva_padova_patients,
    nightscout_to_dataframe,
    nightscout_to_openaps_inputs,
)
from iints.sdk2 import PatientSpec, create_virtual_patient


def test_uva_padova_30vp_catalog_and_steady_state() -> None:
    if not is_simglucose_available():
        pytest.skip("Optional dependency 'simglucose' is not installed in this environment")
    all_pts = list_uva_padova_patients()
    assert len(all_pts) == 30
    assert len(list_uva_padova_patients("child")) == 10
    assert len(list_uva_padova_patients("adolescent")) == 10
    assert len(list_uva_padova_patients("adult")) == 10

    cohort_specs = build_uva_padova_sdk2_cohort(unseen_fraction=0.30, seed=42)
    assert len(cohort_specs) == 30
    assert {s.split for s in cohort_specs} == {"dev", "unseen"}

    # Verify sdk2 ExternalSimglucoseAdapter on pediatric, adolescent, and adult profiles
    for pname in ("child#003", "adolescent#004", "adult#006"):
        vp = create_virtual_patient(PatientSpec(model="simglucose", profile=pname))
        vp.reset()
        g0 = vp.true_glucose_mgdl
        prof = next(p for p in all_pts if p.patient_name == pname)
        g1 = vp.step(5.0, prof.basal_rate_u_per_hr * (5.0 / 60.0), 0.0, 0.0)
        assert abs(g1 - g0) < 0.05


def test_highlevel_run_simulation_supports_simglucose_patient_id(tmp_path: Path) -> None:
    if not is_simglucose_available():
        pytest.skip("Optional dependency 'simglucose' is not installed in this environment")
    out = run_simulation(
        algorithm=StandardPumpAlgorithm,
        patient_model_type="simglucose",
        patient_id="child#002",
        duration_minutes=90,
        time_step=5,
        seed=42,
        output_dir=tmp_path / "sg_run",
        compare_baselines=False,
        export_audit=False,
        generate_report=False,
        predictor="v2_risk_aware_int8",
    )
    df = out["results"]
    assert len(df) == 18
    assert df["glucose_actual_mgdl"].notna().all()
    assert df["predicted_glucose_30min"].dropna().size > 0


def test_openaps_oref1_wire_protocol_and_v2_pisa_uam_guards() -> None:
    profile = {
        "min_bg": 105.0,
        "max_bg": 115.0,
        "sens": 45.0,
        "carb_ratio": 10.0,
        "current_basal": 1.0,
        "dia": 5.0,
        "max_iob": 6.0,
        "maxSMBBasalMinutes": 30.0,
        "enableUAM": True,
        "enableSMB_always": True,
        "suspend_threshold": 75.0,
    }

    # 1. Active PISA compression cliff: 122 -> 121 -> ... -> 78 mg/dL in 10 min with zero insulin bolus
    chron_pisa = [122, 122, 121, 122, 121, 120, 121, 120, 119, 118, 96, 78]
    entries_pisa = [
        {"sgv": g, "date": 1_764_662_400_000 + i * 300_000}
        for i, g in enumerate(chron_pisa)
    ][::-1]

    bridge = SimulatorV2PredictorBridge(online_adaptation=False, prediction_mode="median")
    rows_pisa = [
        [float(g), 0.1, 0.0, 45.0, 10.0, 1.0, (float(g) - float(chron_pisa[i - 1] if i > 0 else g)) / 5.0]
        for i, g in enumerate(chron_pisa)
    ]
    v2_pisa = bridge.predict_trajectory(np.asarray([rows_pisa], dtype=np.float64))

    sug_std = compute_openaps_oref1_suggested(
        entries_pisa, profile, iob_entries=[{"iob": 0.1, "activity": 0.001}], meal_data={"mealCOB": 0.0},
        v2_forecast=None, v2_guard_enabled=False,
    )
    sug_v2 = compute_openaps_oref1_suggested(
        entries_pisa, profile, iob_entries=[{"iob": 0.1, "activity": 0.001}], meal_data={"mealCOB": 0.0},
        v2_forecast=v2_pisa, v2_guard_enabled=True,
    )
    assert sug_std["rate"] == 0.0  # Standard oref1 starves basal on false compression cliff
    assert "IINTS_V2" in sug_v2["predBGs"]
    assert sug_v2["iints_v2_guard"]["pisa_compression_active"] is True
    assert sug_v2["iints_v2_guard"]["false_zero_temp_prevented"] is True
    assert sug_v2["rate"] == pytest.approx(1.0)
    assert "units" not in sug_v2  # Zero SMB during fault

    # 2. Post-PISA compression release rebound: 78 -> 104 -> 128 mg/dL (+50 mg/dL in 10 min, COB=0)
    chron_reb = [121, 120, 121, 120, 119, 118, 96, 78, 79, 82, 106, 130]
    entries_reb = [
        {"sgv": g, "date": 1_764_662_400_000 + i * 300_000}
        for i, g in enumerate(chron_reb)
    ][::-1]
    bridge.reset()
    rows_reb = [
        [float(g), 0.1, 0.0, 45.0, 10.0, 1.0, (float(g) - float(chron_reb[i - 1] if i > 0 else g)) / 5.0]
        for i, g in enumerate(chron_reb)
    ]
    v2_reb = bridge.predict_trajectory(np.asarray([rows_reb], dtype=np.float64))

    reb_std = compute_openaps_oref1_suggested(
        entries_reb, profile, iob_entries=[{"iob": 0.1, "activity": 0.001}], meal_data={"mealCOB": 0.0},
        v2_forecast=None, v2_guard_enabled=False,
    )
    reb_v2 = compute_openaps_oref1_suggested(
        entries_reb, profile, iob_entries=[{"iob": 0.1, "activity": 0.001}], meal_data={"mealCOB": 0.0},
        v2_forecast=v2_reb, v2_guard_enabled=True, post_pisa_recent_steps=5,
    )
    # Standard oref1 misclassifies compression rebound as UAM and fires an SMB!
    assert reb_std.get("units", 0.0) > 0.1
    # v2-guarded oref1 quarantines the false post-PISA UAM SMB!
    assert reb_v2["iints_v2_guard"]["uam_smb_quarantined"] is True
    assert reb_v2.get("units", 0.0) == 0.0

    # 3. Genuine Unannounced Meal (smooth physiological rise, no preceding PISA fault): UAM SMB preserved!
    chron_meal = [112, 113, 114, 116, 119, 123, 128, 134, 141, 149, 157, 165]
    entries_meal = [
        {"sgv": g, "date": 1_764_662_400_000 + i * 300_000}
        for i, g in enumerate(chron_meal)
    ][::-1]
    bridge.reset()
    rows_meal = [
        [float(g), 0.2, 0.0, 45.0, 10.0, 1.0, (float(g) - float(chron_meal[i - 1] if i > 0 else g)) / 5.0]
        for i, g in enumerate(chron_meal)
    ]
    v2_meal = bridge.predict_trajectory(np.asarray([rows_meal], dtype=np.float64))
    meal_v2 = compute_openaps_oref1_suggested(
        entries_meal, profile, iob_entries=[{"iob": 0.2, "activity": 0.002}], meal_data={"mealCOB": 0.0},
        v2_forecast=v2_meal, v2_guard_enabled=True, post_pisa_recent_steps=0,
    )
    assert meal_v2["iints_v2_guard"]["uam_smb_quarantined"] is False
    assert meal_v2.get("units", 0.0) > 0.1


def test_nightscout_cgmsim_roundtrip_and_openaps_conversion() -> None:
    df_orig = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-12-01T08:00:00Z", periods=15, freq="5min"),
            "glucose": np.linspace(115.0, 155.0, 15),
            "bolus": [3.0 if i == 2 else 0.0 for i in range(15)],
            "carbs": [45.0 if i == 2 else 0.0 for i in range(15)],
            "basal": [0.9] * 15,
        }
    )
    bundle = dataframe_to_nightscout_bundle(df_orig)
    assert bundle["clinical_use"] is False
    assert len(bundle["entries"]) == 15
    assert len(bundle["treatments"]) == 1

    df_back = nightscout_to_dataframe(bundle["entries"], bundle["treatments"], default_basal_u_hr=0.9)
    assert len(df_back) == 15
    assert float(df_back["carbs"].sum()) == pytest.approx(45.0)
    assert float(df_back["bolus"].sum()) == pytest.approx(3.0)

    oaps_in = nightscout_to_openaps_inputs(
        bundle["entries"], bundle["treatments"], {"current_basal": 0.9, "dia": 5.0}
    )
    assert oaps_in["iob_entries"][0]["iob"] > 0.5
    assert oaps_in["meal_data"]["mealCOB"] > 10.0


@pytest.mark.parametrize("backend", ("simglucose", "hovorka", "bergman"))
def test_gymnasium_closed_loop_env_compliance(backend: str) -> None:
    if not GYMNASIUM_AVAILABLE:
        pytest.skip("Optional dependency 'gymnasium' is not installed in this environment")
    if backend == "simglucose" and not is_simglucose_available():
        pytest.skip("Optional dependency 'simglucose' is not installed in this environment")
    from gymnasium.utils.env_checker import check_env

    env = IINTSClosedLoopGymEnv(
        patient_backend=backend,  # type: ignore[arg-type]
        patient_id="adolescent#002",
        episode_hours=2.0,
        include_v2_forecast=True,
        pisa_at_step=6,
        seed=7,
    )
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=7)
    assert obs.shape == (8,)
    assert info["clinical_use"] is False
    obs2, reward, term, trunc, info2 = env.step(np.array([1.0], dtype=np.float32))
    assert obs2.shape == (8,)
    assert np.isfinite(reward)
    assert isinstance(term, bool) and isinstance(trunc, bool)


def test_calibrated_clinical_replay_twin_zero_leakage_and_identity_axiom() -> None:
    ts = pd.date_range("2026-11-01T00:00:00Z", periods=220, freq="5min")
    rng = np.random.default_rng(19)
    glucose = 130.0 + 25.0 * np.sin(np.linspace(0, 4 * np.pi, 220)) + rng.normal(0.0, 2.0, size=220)
    carbs = np.zeros(220)
    carbs[30] = 50.0
    carbs[150] = 60.0
    bolus = np.zeros(220)
    bolus[30] = 4.5
    bolus[150] = 5.5
    df = pd.DataFrame(
        {"timestamp": ts, "glucose": glucose, "bolus": bolus, "basal": 0.95, "carbs": carbs}
    )
    train_df = df.iloc[:144].reset_index(drop=True)
    replay_df = df.iloc[144:].reset_index(drop=True)

    twin = CalibratedClinicalReplayTwin(subject_id="test_pt_01", cohort="unit_test")
    summary = twin.fit_from_clinical_dataframe(train_df)
    assert summary.zero_leakage_verified is True

    # Must reject overlapping timestamps (temporal leakage protection)
    with pytest.raises(ValueError, match="Temporal leakage detected"):
        twin.replay_heldout_window(df.iloc[120:180].reset_index(drop=True))

    # Identity axiom: replaying historical insulin yields exact zero RMSE vs historical BG
    ident = twin.replay_heldout_window(replay_df, controller=None)
    assert ident["identity_deviation_rmse_mgdl"] == pytest.approx(0.0, abs=1e-9)

    # Counterfactual closed-loop controller with v2 PISA supervision
    ctrl = OpenAPSOref1WireBridgeAlgorithm(
        {
            "basal_rate_u_per_hr": summary.basal_rate_u_per_hr,
            "isf": summary.estimated_isf_mgdl_per_u,
            "icr": summary.estimated_icr_g_per_u,
            "v2_guard_enabled": True,
        }
    )
    cf = twin.replay_heldout_window(replay_df, controller=ctrl, pisa_start_step=15, pisa_drop_mgdl=35.0)
    assert cf["counterfactual_metrics"]["n_points"] == len(replay_df)
    assert cf["clinical_use"] is False


def test_cli_studio_and_tauri_interop_surfaces(tmp_path: Path) -> None:
    runner = CliRunner()
    res_list = runner.invoke(app, ["interop", "list-couplings", "--json"])
    assert res_list.exit_code == 0
    payload_list = json.loads(res_list.stdout)
    assert payload_list["clinical_use"] is False
    assert len(payload_list["couplings"]) == 5

    if is_simglucose_available():
        res_uva = runner.invoke(app, ["interop", "uva-padova-cohort", "--age-group", "child", "--json"])
        assert res_uva.exit_code == 0
        assert json.loads(res_uva.stdout)["count"] == 10

    g_path = tmp_path / "glucose.json"
    p_path = tmp_path / "profile.json"
    s_path = tmp_path / "suggested.json"
    g_path.write_text(
        json.dumps([{"sgv": 135, "date": 1764662400000 - i * 300000} for i in range(12)]),
        encoding="utf-8",
    )
    p_path.write_text(
        json.dumps({"min_bg": 105, "max_bg": 115, "sens": 45, "carb_ratio": 10, "current_basal": 0.9, "dia": 5}),
        encoding="utf-8",
    )
    res_oref = runner.invoke(
        app, ["interop", "oref-enact", "--glucose", str(g_path), "--profile", str(p_path), "--output", str(s_path)]
    )
    assert res_oref.exit_code == 0
    assert s_path.is_file()
    sug = json.loads(s_path.read_text(encoding="utf-8"))
    assert "IINTS_V2" in sug["predBGs"]

    # FastAPI Research Studio interop routes
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from iints.studio.app import create_studio_app

    client = TestClient(create_studio_app(tmp_path / "studio"))
    st_res = client.get("/api/interop/status")
    assert st_res.status_code == 200
    assert st_res.json()["clinical_use"] is False

    if is_simglucose_available():
        uva_res = client.get("/api/interop/uva-padova-patients?age_group=adult")
        assert uva_res.status_code == 200
        assert uva_res.json()["count"] == 10

    # Tauri Desktop Bridge interop subcommands
    env = {**os.environ, "PYTHONPATH": str(Path.cwd() / "src")}
    tb_status = subprocess.run(
        [sys.executable, "-m", "iints_desktop.tauri_bridge", "interop-status"],
        check=True, capture_output=True, text=True, env=env,
    )
    tb_data = json.loads(tb_status.stdout)
    assert tb_data["ok"] is True
    assert tb_data["data"]["clinical_use"] is False

    tb_oref = subprocess.run(
        [
            sys.executable, "-m", "iints_desktop.tauri_bridge", "interop-oref-enact",
            "--glucose", str(g_path), "--profile", str(p_path),
        ],
        check=True, capture_output=True, text=True, env=env,
    )
    tb_oref_data = json.loads(tb_oref.stdout)
    assert tb_oref_data["ok"] is True
    assert "IINTS_V2" in tb_oref_data["data"]["suggested"]["predBGs"]


def test_patient_model_domain_error_is_multiprocessing_picklable() -> None:
    import pickle
    from iints.core.patient.models import PatientModelDomainError

    err = PatientModelDomainError(
        "Hovorka ODE left domain",
        current_glucose=42.5,
        proposed_glucose=18.2,
    )
    restored = pickle.loads(pickle.dumps(err))
    assert isinstance(restored, PatientModelDomainError)
    assert restored.current_glucose == pytest.approx(42.5)
    assert restored.proposed_glucose == pytest.approx(18.2)
    assert "Hovorka ODE left domain" in str(restored)
