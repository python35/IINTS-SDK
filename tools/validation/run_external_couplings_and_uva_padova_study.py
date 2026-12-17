"""Pre-Registered Multi-Simulator (`UVA/Padova N=30`), OpenAPS `oref1` Wire Coupling, and `N=36` Real-Cohort Counterfactual `ReplayTwin` Study.

Executes protocol `IINTS-EXT-COUPLINGS-UVA30-OPENAPS-REPLAYTWIN-V1` after cryptographically
verifying both the pre-registration lock (`preregistered_protocol.sha256`) and the frozen
`3,196 B` Generation `v2` weights (`6797a6b4f138458498b7cb3d6d1ac883ff2f4467562410c6152d03d25ab5c4e3`).

Safety Boundary: `CLINICAL_USE = False`, `MEDICAL_DEVICE = False`. Pre-clinical research only.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from iints.api.base_algorithm import AlgorithmInput, InsulinAlgorithm
from iints.core.algorithms.research_meal_mpc import ResearchMPCConfig, ResearchMealMPC
from iints.core.algorithms.whitebox_aid_pump import TrajectoryImpulsePumpAlgorithm
from iints.core.control.linear_plant import linearise
from iints.core.control.meal_observer import MealLinearModel
from iints.core.patient.hovorka_model import HovorkaParameters, HovorkaPatientModel
from iints.emulation.tandem_controliq import TandemControlIQEmulator
from iints.forecasting.data.azt1d_adapter import discover_canonical_azt1d_csvs
from iints.forecasting.data.hupa_ucm_adapter import (
    HUPA_ROCHE_DIRECT_GRAMS_SUBJECTS,
    discover_canonical_hupa_csvs,
)
from iints.forecasting.data.ohio_physiological import PKPDConfig
from iints.forecasting.data.shanghai_t1dm_adapter import (
    _parse_single_shanghai_excel,
    discover_canonical_shanghai_t1dm_files,
)
from iints.forecasting.sdk_bridge import SimulatorV2PredictorBridge
from iints.interop import (
    CalibratedClinicalReplayTwin,
    OpenAPSOref1WireBridgeAlgorithm,
    compute_consensus_glycemic_metrics,
    create_uva_padova_patient,
    list_uva_padova_patients,
)
from iints.research.statistics import holm_bonferroni

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "results" / "external_couplings_and_uva_padova_validation"
FIG_DIR = REPO_ROOT / "docs" / "neural_forecasting" / "figures"
EXPECTED_WEIGHTS_SHA256 = "6797a6b4f138458498b7cb3d6d1ac883ff2f4467562410c6152d03d25ab5c4e3"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def _verify_preregistration() -> Dict[str, Any]:
    proto_path = OUT_DIR / "preregistered_protocol.json"
    lock_path = OUT_DIR / "preregistered_protocol.sha256"
    weights_path = REPO_ROOT / "src" / "iints" / "forecasting" / "models" / "bundled_mcu_v2_weights.py"

    if not proto_path.is_file() or not lock_path.is_file():
        raise RuntimeError("Missing pre-registered protocol or SHA-256 lock file!")
    expected_proto_sha = lock_path.read_text(encoding="utf-8-sig").strip().split()[0].lower()
    actual_proto_sha = _sha256(proto_path)
    if actual_proto_sha != expected_proto_sha:
        raise RuntimeError(f"Protocol SHA-256 mismatch: {actual_proto_sha} != {expected_proto_sha}")

    actual_weights_sha = _sha256(weights_path)
    if actual_weights_sha != EXPECTED_WEIGHTS_SHA256:
        raise RuntimeError(f"Frozen v2 weights SHA-256 mismatch: {actual_weights_sha}")

    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    proto["_verified_protocol_sha256"] = actual_proto_sha
    proto["_verified_weights_sha256"] = actual_weights_sha
    return proto


def _paired_wilcoxon_and_ci(
    diff: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261202,
) -> Dict[str, float]:
    arr = np.asarray(diff, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean_delta": 0.0, "median_delta": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_wilcoxon": 1.0}
    mean_d = float(np.mean(arr))
    med_d = float(np.median(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.mean(arr[idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    if np.all(np.abs(arr) < 1e-12):
        p_val = 1.0
    else:
        try:
            res = wilcoxon(arr, zero_method="pratt", alternative="two-sided")
            p_val = float(res.pvalue)
        except Exception:
            p_val = 1.0
    return {
        "n": n,
        "mean_delta": round(mean_d, 4),
        "median_delta": round(med_d, 4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "p_wilcoxon": float(p_val),
    }


def _clock_to_step(clock_hour: float, start_hour: float = 6.0, step_min: int = 5) -> int:
    rel_h = (clock_hour - start_hour) % 24.0
    return int(round((rel_h * 60.0) / step_min))


def _run_uva_padova_single_loop(
    patient_name: str,
    prof: Any,
    controller: InsulinAlgorithm,
    *,
    predictor_mode: Optional[str],
    seed: int,
) -> Dict[str, Any]:
    """Execute a 24h (288-step) closed-loop simulation on a UVA/Padova Dalla Man patient."""
    n_steps = 288
    dt = 5.0
    pt = create_uva_padova_patient(patient_name, isf_mode="quest_cf")
    controller.reset()

    pred_bridge: Optional[SimulatorV2PredictorBridge] = None
    if predictor_mode is not None:
        pred_bridge = SimulatorV2PredictorBridge(
            online_adaptation=True,
            prediction_mode=predictor_mode,
            start_minute_of_day=360.0,
            step_minutes=dt,
        )

    bw = float(prof.body_weight_kg)
    # Weight-scaled meals (`g`) per pre-registered protocol (`start = 06:00`)
    meals_by_step: Dict[int, Tuple[float, float, str]] = {
        _clock_to_step(7.5): (round(0.65 * bw, 1), round(0.65 * bw, 1), "breakfast"),
        _clock_to_step(12.5): (round(0.90 * bw, 1), round(0.90 * bw, 1), "lunch"),
        _clock_to_step(16.0): (round(0.40 * bw, 1), 0.0, "unannounced_snack"),
        _clock_to_step(19.0): (round(0.85 * bw, 1), round(0.85 * bw, 1), "dinner"),
    }
    drop_start = _clock_to_step(14.0)
    drop_steps = 3  # 15m
    pisa1_start = _clock_to_step(1.5)  # 01:30 AM (step 234)
    pisa2_start = _clock_to_step(4.0)  # 04:00 AM (step 264)
    pisa_len = 5  # 25m
    pisa_drop = 38.0

    rng = np.random.default_rng(seed)
    noise_vec = rng.normal(0.0, 4.0, size=n_steps)

    true_bg = np.zeros(n_steps, dtype=np.float64)
    sensor_cgm = np.full(n_steps, np.nan, dtype=np.float64)
    ins_total = np.zeros(n_steps, dtype=np.float64)
    corr_bolus = np.zeros(n_steps, dtype=np.float64)
    basal_deliv = np.zeros(n_steps, dtype=np.float64)
    pred30_arr = np.full(n_steps, np.nan, dtype=np.float64)
    iob_trace = np.zeros(n_steps, dtype=np.float64)
    cob_trace = np.zeros(n_steps, dtype=np.float64)

    last_valid_g = float(pt.current_glucose)
    prev_valid_g = last_valid_g
    win_buf: List[List[float]] = []

    false_pisa_zero_temps = 0
    post_pisa_smb_u = 0.0
    unannounced_snack_smb_u = 0.0
    snack_step = _clock_to_step(16.0)

    for k in range(n_steps):
        bg_now = float(pt.current_glucose)
        true_bg[k] = bg_now

        in_drop = drop_start <= k < (drop_start + drop_steps)
        in_pisa1 = pisa1_start <= k < (pisa1_start + pisa_len)
        in_pisa2 = pisa2_start <= k < (pisa2_start + pisa_len)
        in_pisa = in_pisa1 or in_pisa2
        in_post_pisa = (
            (pisa1_start + pisa_len) <= k < (pisa1_start + pisa_len + 6)
            or (pisa2_start + pisa_len) <= k < (pisa2_start + pisa_len + 6)
        )
        in_snack_window = snack_step <= k < (snack_step + 18)

        if in_drop:
            obs_g: Optional[float] = None
            alg_g = last_valid_g
        else:
            if in_pisa1:
                rel = k - pisa1_start
            elif in_pisa2:
                rel = k - pisa2_start
            else:
                rel = -1
            if rel >= 0:
                ramp = 0.60 if rel == 0 else (0.85 if rel == pisa_len - 1 else 1.0)
                val_g = float(np.clip(bg_now + noise_vec[k] - ramp * pisa_drop, 28.0, 500.0))
            else:
                val_g = float(np.clip(bg_now + noise_vec[k], 28.0, 500.0))
            obs_g = val_g
            prev_valid_g = last_valid_g
            last_valid_g = val_g
            alg_g = val_g
        sensor_cgm[k] = float(obs_g) if obs_g is not None else float("nan")

        trend = (alg_g - prev_valid_g) / dt
        iob_u = float(pt.insulin_on_board)
        cob_g = float(pt.carbs_on_board)
        iob_trace[k] = iob_u
        cob_trace[k] = cob_g
        true_carbs, ann_carbs, _ = meals_by_step.get(k, (0.0, 0.0, ""))

        pred30: Optional[float] = None
        if pred_bridge is not None:
            row7 = [
                alg_g,
                max(0.0, iob_u),
                max(0.0, cob_g),
                float(prof.quest_cf_mgdl_per_u),
                float(prof.quest_cr_g_per_u),
                float(prof.basal_rate_u_per_hr),
                trend,
            ]
            if not win_buf:
                win_buf = [list(row7) for _ in range(11)]
            win_buf.append(row7)
            if len(win_buf) > 12:
                win_buf.pop(0)
            pred30 = float(pred_bridge.predict(np.asarray([win_buf], dtype=np.float64))[0])
            pred30_arr[k] = pred30

        inp = AlgorithmInput(
            current_glucose=alg_g,
            time_step=dt,
            insulin_on_board=max(0.0, iob_u),
            carb_intake=ann_carbs,
            current_time=float(k * dt),
            carbs_on_board=max(0.0, cob_g),
            isf=float(prof.quest_cf_mgdl_per_u),
            icr=float(prof.quest_cr_g_per_u),
            dia_minutes=300.0,
            basal_rate_u_per_hr=float(prof.basal_rate_u_per_hr),
            glucose_trend_mgdl_min=trend,
            predicted_glucose_30min=pred30,
        )
        dec = controller.predict_insulin(inp)
        u_step = max(0.0, float(dec.get("total_insulin_delivered", 0.0)))
        c_step = max(0.0, float(dec.get("correction_bolus", 0.0)))
        b_step = max(0.0, float(dec.get("basal_insulin", 0.0)))

        # Independent supervisor PLGS for non-OpenAPS controllers (mirrors core Simulator)
        if not isinstance(controller, OpenAPSOref1WireBridgeAlgorithm):
            eff_p30 = pred30 if pred30 is not None else (alg_g + 30.0 * trend)
            if eff_p30 < 72.0 and ann_carbs == 0.0:
                u_step = 0.0
                c_step = 0.0
                b_step = 0.0

        if hasattr(controller, "record_delivery"):
            controller.record_delivery(u_step, dt)

        ins_total[k] = u_step
        corr_bolus[k] = c_step
        basal_deliv[k] = b_step

        if in_pisa and bg_now >= 90.0 and u_step < 1e-4:
            false_pisa_zero_temps += 1
        if in_post_pisa:
            post_pisa_smb_u += c_step
        if in_snack_window:
            unannounced_snack_smb_u += c_step

        pt.update(dt, u_step, carb_intake=true_carbs, current_time=float(k * dt))

    m_all = compute_consensus_glycemic_metrics(true_bg)
    # Nocturnal window: 00:00 to 06:00 (steps 216..288)
    noct_bg = true_bg[216:]
    noct_tbr70 = float(np.sum(noct_bg < 70.0) * 100.0 / len(noct_bg))
    noct_min_bg = float(np.min(noct_bg))
    snack_peak_bg = float(np.max(true_bg[snack_step : min(n_steps, snack_step + 36)]))

    return {
        "patient_name": patient_name,
        "age_group": prof.age_group,
        "tdi_u": prof.tdi_units_per_day,
        **m_all,
        "nocturnal_tbr_lt70_pct": round(noct_tbr70, 3),
        "nocturnal_min_bg_mgdl": round(noct_min_bg, 2),
        "snack_peak_bg_mgdl": round(snack_peak_bg, 2),
        "false_pisa_shutoffs": int(false_pisa_zero_temps),
        "post_pisa_rebound_smb_u": round(float(post_pisa_smb_u), 4),
        "unannounced_snack_smb_u": round(float(unannounced_snack_smb_u), 4),
        "total_insulin_u": round(float(np.sum(ins_total)), 3),
        "traces": {
            "true_bg": true_bg,
            "sensor_cgm": sensor_cgm,
            "ins_total": ins_total,
            "corr_bolus": corr_bolus,
            "pred30": pred30_arr,
            "iob": iob_trace,
            "cob": cob_trace,
        },
    }


def _score_forecasters_on_trace(prof: Any, traces: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Score linear persistence, frozen v2, and online-quarantined v2 directly on a recorded 24h trace."""
    true_bg = traces["true_bg"]
    cgm_raw = traces["sensor_cgm"]
    iob_arr = traces["iob"]
    cob_arr = traces["cob"]

    v2_off = SimulatorV2PredictorBridge(online_adaptation=False, start_minute_of_day=360.0)
    v2_on = SimulatorV2PredictorBridge(online_adaptation=True, start_minute_of_day=360.0)

    err_lin_30, err_off_30, err_on_30 = [], [], []
    err_lin_60, err_off_60, err_on_60 = [], [], []
    err_lin_pisa, err_off_pisa, err_on_pisa = [], [], []
    cov90_off, cov90_on = [], []
    rho_vals = []

    pisa1_s, pisa2_s = _clock_to_step(1.5), _clock_to_step(4.0)
    cgm_ffill = pd.Series(cgm_raw).ffill().bfill().to_numpy(dtype=np.float64)

    win_7: List[List[float]] = []
    for k in range(288):
        g_k = float(cgm_ffill[k])
        prev_g = float(cgm_ffill[k - 1]) if k > 0 else g_k
        tr = (g_k - prev_g) / 5.0
        win_7.append([g_k, float(iob_arr[k]), float(cob_arr[k]), prof.quest_cf_mgdl_per_u, prof.quest_cr_g_per_u, prof.basal_rate_u_per_hr, tr])
        if len(win_7) > 12:
            win_7.pop(0)
        if k < 11:
            continue

        x_sim = np.asarray([win_7], dtype=np.float64)
        d_off = v2_off.predict_trajectory(x_sim)
        d_on = v2_on.predict_trajectory(x_sim)
        rho_vals.append(float(d_on["tdd_rho_iob"]))

        if k + 6 < 288:
            y30 = float(true_bg[k + 6])
            lin30 = float(np.clip(g_k + 30.0 * tr, 20.0, 600.0))
            err_lin_30.append(abs(lin30 - y30))
            err_off_30.append(abs(float(d_off["median_mgdl"][1]) - y30))
            err_on_30.append(abs(float(d_on["median_mgdl"][1]) - y30))
            cov90_off.append(1.0 if d_off["pi90_lo_mgdl"][1] <= y30 <= d_off["pi90_hi_mgdl"][1] else 0.0)
            cov90_on.append(1.0 if d_on["pi90_lo_mgdl"][1] <= y30 <= d_on["pi90_hi_mgdl"][1] else 0.0)
            if (pisa1_s <= k < pisa1_s + 5) or (pisa2_s <= k < pisa2_s + 5):
                err_lin_pisa.append(abs(lin30 - y30))
                err_off_pisa.append(abs(float(d_off["median_mgdl"][1]) - y30))
                err_on_pisa.append(abs(float(d_on["median_mgdl"][1]) - y30))

        if k + 12 < 288:
            y60 = float(true_bg[k + 12])
            lin60 = float(np.clip(g_k + 60.0 * tr, 20.0, 600.0))
            err_lin_60.append(abs(lin60 - y60))
            err_off_60.append(abs(float(d_off["median_mgdl"][2]) - y60))
            err_on_60.append(abs(float(d_on["median_mgdl"][2]) - y60))

    return {
        "patient_name": prof.patient_name,
        "age_group": prof.age_group,
        "tdi_u_day": round(prof.tdi_units_per_day, 2),
        "mean_tdd_rho": round(float(np.mean(rho_vals)), 4),
        "mae30_linear": round(float(np.mean(err_lin_30)), 3),
        "mae30_v2_frozen": round(float(np.mean(err_off_30)), 3),
        "mae30_v2_online": round(float(np.mean(err_on_30)), 3),
        "mae60_linear": round(float(np.mean(err_lin_60)), 3),
        "mae60_v2_frozen": round(float(np.mean(err_off_60)), 3),
        "mae60_v2_online": round(float(np.mean(err_on_60)), 3),
        "pisa_mae30_linear": round(float(np.mean(err_lin_pisa)), 3),
        "pisa_mae30_v2_frozen": round(float(np.mean(err_off_pisa)), 3),
        "pisa_mae30_v2_online": round(float(np.mean(err_on_pisa)), 3),
        "pi90_cov_v2_frozen_pct": round(float(np.mean(cov90_off) * 100.0), 2),
        "pi90_cov_v2_online_pct": round(float(np.mean(cov90_on) * 100.0), 2),
    }


def _uva_patient_worker(task: Tuple[int, Any]) -> Dict[str, Any]:
    idx, prof = task
    base_seed = 5000 + idx
    hov_ref = HovorkaPatientModel(
        initial_glucose=115.0,
        basal_insulin_rate=prof.basal_rate_u_per_hr,
        hovorka_params=HovorkaParameters(body_weight_kg=prof.body_weight_kg),
    )
    mpc_lin_model = MealLinearModel.from_plant(linearise(hov_ref))
    mpc_cfg = ResearchMPCConfig(
        horizon_steps=12,
        max_rate_u_per_h=max(4.0, 4.0 * prof.basal_rate_u_per_hr),
    )

    def _make_tandem() -> TandemControlIQEmulator:
        emu = TandemControlIQEmulator()
        emu.behavior.carb_ratio = float(prof.quest_cr_g_per_u)
        emu.behavior.insulin_sensitivity_factor = float(prof.quest_cf_mgdl_per_u)
        emu.behavior.correction_factor = float(prof.quest_cf_mgdl_per_u)
        emu.behavior.basal_limit = max(2.0, 3.0 * float(prof.basal_rate_u_per_hr))
        emu.behavior.max_delivery = max(3.5, 4.0 * float(prof.basal_rate_u_per_hr))
        return emu

    specs: List[Tuple[str, Callable[[], InsulinAlgorithm], Optional[str]]] = [
        (
            "openaps_oref1_standard",
            lambda: OpenAPSOref1WireBridgeAlgorithm(
                {
                    "basal_rate_u_per_hr": prof.basal_rate_u_per_hr,
                    "isf": prof.quest_cf_mgdl_per_u,
                    "icr": prof.quest_cr_g_per_u,
                    "tdd": prof.tdi_units_per_day,
                    "v2_guard_enabled": False,
                }
            ),
            None,
        ),
        (
            "openaps_oref1_v2_guarded",
            lambda: OpenAPSOref1WireBridgeAlgorithm(
                {
                    "basal_rate_u_per_hr": prof.basal_rate_u_per_hr,
                    "isf": prof.quest_cf_mgdl_per_u,
                    "icr": prof.quest_cr_g_per_u,
                    "tdd": prof.tdi_units_per_day,
                    "v2_guard_enabled": True,
                }
            ),
            None,
        ),
        ("tandem_ciq_standard", _make_tandem, None),
        ("tandem_ciq_v2_risk_aware", _make_tandem, "risk_aware"),
        ("research_meal_mpc_standard", lambda: ResearchMealMPC(mpc_lin_model, mpc_cfg), None),
        ("research_meal_mpc_v2_risk_aware", lambda: ResearchMealMPC(mpc_lin_model, mpc_cfg), "risk_aware"),
    ]

    pt_runs: Dict[str, Dict[str, Any]] = {}
    cl_rows_local: List[Dict[str, Any]] = []
    for ctrl_id, factory_fn, p_mode in specs:
        res = _run_uva_padova_single_loop(
            prof.patient_name, prof, factory_fn(), predictor_mode=p_mode, seed=base_seed
        )
        pt_runs[ctrl_id] = res
        row_clean = {k: v for k, v in res.items() if k != "traces"}
        row_clean["controller"] = ctrl_id
        cl_rows_local.append(row_clean)

    fc_row = _score_forecasters_on_trace(prof, pt_runs["openaps_oref1_standard"]["traces"])
    ex_trace = None
    if prof.patient_name == "adult#003":
        ex_trace = {
            "patient_name": prof.patient_name,
            "std_true_bg": pt_runs["openaps_oref1_standard"]["traces"]["true_bg"],
            "v2_true_bg": pt_runs["openaps_oref1_v2_guarded"]["traces"]["true_bg"],
            "std_cgm": pt_runs["openaps_oref1_standard"]["traces"]["sensor_cgm"],
            "std_smb": pt_runs["openaps_oref1_standard"]["traces"]["corr_bolus"],
            "v2_smb": pt_runs["openaps_oref1_v2_guarded"]["traces"]["corr_bolus"],
        }
    return {"fc_row": fc_row, "cl_rows": cl_rows_local, "example_traces": ex_trace}


def _clinical_replay_worker(task: Tuple[str, str, pd.DataFrame]) -> Dict[str, Any]:
    cohort_id, sid, full_df = task
    split_idx = int(round(len(full_df) * 0.70))
    train_df = full_df.iloc[:split_idx].reset_index(drop=True)
    heldout_24h = _select_clean_heldout_24h(full_df.iloc[split_idx:], steps=288)

    twin = CalibratedClinicalReplayTwin(subject_id=sid, cohort=cohort_id, body_weight_kg=70.0)
    cal_sum = twin.fit_from_clinical_dataframe(train_df, max_calibration_steps=216)

    r_hist = twin.replay_heldout_window(heldout_24h, controller=None)
    assert r_hist["identity_deviation_rmse_mgdl"] < 1e-8

    c_oref_std = OpenAPSOref1WireBridgeAlgorithm(
        {
            "basal_rate_u_per_hr": cal_sum.basal_rate_u_per_hr,
            "isf": cal_sum.estimated_isf_mgdl_per_u,
            "icr": cal_sum.estimated_icr_g_per_u,
            "tdd": cal_sum.estimated_tdd_u,
            "v2_guard_enabled": False,
        }
    )
    r_oref_std = twin.replay_heldout_window(
        heldout_24h, controller=c_oref_std, predictor=None,
        pisa_start_step=210, pisa_duration_steps=5, pisa_drop_mgdl=38.0,
        dropout_start_step=96, dropout_duration_steps=3,
    )

    c_oref_v2 = OpenAPSOref1WireBridgeAlgorithm(
        {
            "basal_rate_u_per_hr": cal_sum.basal_rate_u_per_hr,
            "isf": cal_sum.estimated_isf_mgdl_per_u,
            "icr": cal_sum.estimated_icr_g_per_u,
            "tdd": cal_sum.estimated_tdd_u,
            "v2_guard_enabled": True,
        }
    )
    r_oref_v2 = twin.replay_heldout_window(
        heldout_24h, controller=c_oref_v2, predictor=None,
        pisa_start_step=210, pisa_duration_steps=5, pisa_drop_mgdl=38.0,
        dropout_start_step=96, dropout_duration_steps=3,
    )

    c_traj_std = TrajectoryImpulsePumpAlgorithm(
        {
            "basal_rate_u_per_hr": cal_sum.basal_rate_u_per_hr,
            "isf": cal_sum.estimated_isf_mgdl_per_u,
            "icr": cal_sum.estimated_icr_g_per_u,
        }
    )
    r_traj_std = twin.replay_heldout_window(
        heldout_24h, controller=c_traj_std, predictor=None,
        pisa_start_step=210, pisa_duration_steps=5, pisa_drop_mgdl=38.0,
        dropout_start_step=96, dropout_duration_steps=3,
    )

    c_traj_v2 = TrajectoryImpulsePumpAlgorithm(
        {
            "basal_rate_u_per_hr": cal_sum.basal_rate_u_per_hr,
            "isf": cal_sum.estimated_isf_mgdl_per_u,
            "icr": cal_sum.estimated_icr_g_per_u,
        }
    )
    pred_v2 = SimulatorV2PredictorBridge(online_adaptation=True, prediction_mode="risk_aware")
    r_traj_v2 = twin.replay_heldout_window(
        heldout_24h, controller=c_traj_v2, predictor=pred_v2,
        pisa_start_step=210, pisa_duration_steps=5, pisa_drop_mgdl=38.0,
        dropout_start_step=96, dropout_duration_steps=3,
    )

    rows_local: List[Dict[str, Any]] = []
    for arm_name, rep_obj in (
        ("historical_clinical_reference", r_hist),
        ("openaps_oref1_standard", r_oref_std),
        ("openaps_oref1_v2_guarded", r_oref_v2),
        ("whitebox_trajectory_standard", r_traj_std),
        ("whitebox_trajectory_v2_risk_aware", r_traj_v2),
    ):
        rows_local.append(
            {
                "cohort": cohort_id,
                "subject_id": sid,
                "arm": arm_name,
                **rep_obj["counterfactual_metrics"],
                "false_pisa_shutoffs": rep_obj["false_pisa_shutoffs"],
                "post_pisa_6step_insulin_u": rep_obj["post_pisa_6step_insulin_u"],
                "total_insulin_u": rep_obj["total_counterfactual_insulin_u"],
                "identity_deviation_rmse_mgdl": rep_obj["identity_deviation_rmse_mgdl"],
            }
        )
    return {"cal": cal_sum.to_dict(), "rows": rows_local}


def _load_36_real_clinical_patients() -> List[Tuple[str, str, pd.DataFrame]]:
    """Load 12 AZT1D + 12 HUPA-UCM + 12 ShanghaiT1DM real clinical T1D timelines (zero synthetic data)."""
    out: List[Tuple[str, str, pd.DataFrame]] = []

    # 1. AZT1D (2025, USA, Tandem Control-IQ + Dexcom G6)
    az_root = REPO_ROOT / "data" / "external" / "azt1d_2025" / "extracted" / "AZT1D 2025"
    for p in discover_canonical_azt1d_csvs(az_root):
        raw = pd.read_csv(p)
        cgm_col = "CGM" if "CGM" in raw.columns else "Readings (CGM / BGM)"
        ts = pd.to_datetime(raw["EventDateTime"], errors="coerce")
        g = pd.to_numeric(raw[cgm_col], errors="coerce")
        b = pd.to_numeric(raw["Basal"], errors="coerce")
        b = b.mask((b < 0.0) | (b > 15.0), np.nan).shift(12).ffill().fillna(0.9)  # +60m causal lag
        bol = pd.to_numeric(raw["TotalBolusInsulinDelivered"], errors="coerce").fillna(0.0).clip(0.0, 30.0)
        carb = pd.to_numeric(raw["CarbSize"], errors="coerce").fillna(0.0).clip(0.0, 300.0)
        df = (
            pd.DataFrame({"timestamp": ts, "glucose": g, "basal": b, "bolus": bol, "carbs": carb})
            .dropna(subset=["timestamp"])
            .sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"], keep="first")
            .reset_index(drop=True)
        )
        if int(df["glucose"].notna().sum()) >= 1440:
            m = re.search(r"(\d+)", p.stem)
            sid = f"AZ{int(m.group(1)):02d}" if m else p.stem
            out.append(("AZT1D_2025", sid, df))
        if sum(1 for c, _, _ in out if c == "AZT1D_2025") >= 12:
            break

    # 2. HUPA-UCM (2024, Spain)
    hupa_root = REPO_ROOT / "data" / "external" / "hupa_ucm_2024" / "preprocessed"
    for p in discover_canonical_hupa_csvs(hupa_root):
        sid = p.stem.upper()
        sep = ";" if ";" in p.open("r", encoding="utf-8").readline() else ","
        raw = pd.read_csv(p, sep=sep)
        ts = pd.to_datetime(raw["time"], errors="coerce")
        g = pd.to_numeric(raw["glucose"], errors="coerce")
        b = (pd.to_numeric(raw["basal_rate"], errors="coerce") * 12.0).clip(0.0, 15.0).ffill().fillna(0.85)
        bol = pd.to_numeric(raw["bolus_volume_delivered"], errors="coerce").fillna(0.0).clip(0.0, 35.0)
        cmult = 1.0 if sid in HUPA_ROCHE_DIRECT_GRAMS_SUBJECTS else 10.0
        carb = (pd.to_numeric(raw["carb_input"], errors="coerce").fillna(0.0) * cmult).clip(0.0, 350.0)
        df = (
            pd.DataFrame({"timestamp": ts, "glucose": g, "basal": b, "bolus": bol, "carbs": carb})
            .dropna(subset=["timestamp"])
            .sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"], keep="first")
            .reset_index(drop=True)
        )
        if int(df["glucose"].notna().sum()) >= 1440:
            out.append(("HUPA_UCM_2024", sid, df))
        if sum(1 for c, _, _ in out if c == "HUPA_UCM_2024") >= 12:
            break

    # 3. ShanghaiT1DM (2023, China — all 12 unique subjects SH1001..SH1012, longest admission per subject)
    sh_root = REPO_ROOT / "data" / "external" / "shanghai_t1dm_2023" / "extracted" / "Shanghai_T1DM"
    cfg = PKPDConfig()
    by_subj: Dict[str, pd.DataFrame] = {}
    for p in discover_canonical_shanghai_t1dm_files(sh_root):
        sub_df, _ = _parse_single_shanghai_excel(p, cfg)
        sid = str(sub_df["subject_id"].iloc[0])
        df = pd.DataFrame(
            {
                "timestamp": sub_df["timestamp"],
                "glucose": sub_df["glucose_mgdl"],
                "basal": sub_df["active_basal_u_hr"],
                "bolus": sub_df["bolus_units"],
                "carbs": sub_df["meal_carbs_g"],
            }
        )
        if sid not in by_subj or len(df) > len(by_subj[sid]):
            by_subj[sid] = df
    for sid in sorted(by_subj)[:12]:
        out.append(("SHANGHAI_T1DM_2023", sid, by_subj[sid]))

    return out


def _select_clean_heldout_24h(df_post_split: pd.DataFrame, steps: int = 288) -> pd.DataFrame:
    """Select the first 24h (288-step) window in the held-out split with >=85% finite CGM."""
    if len(df_post_split) <= steps:
        return df_post_split.reset_index(drop=True)
    g_valid = df_post_split["glucose"].notna().to_numpy(dtype=np.float64)
    best_i = 0
    best_frac = -1.0
    for i in range(0, len(df_post_split) - steps + 1, 24):
        frac = float(np.mean(g_valid[i : i + steps]))
        if frac >= 0.92:
            return df_post_split.iloc[i : i + steps].reset_index(drop=True)
        if frac > best_frac:
            best_frac = frac
            best_i = i
    return df_post_split.iloc[best_i : best_i + steps].reset_index(drop=True)


def _render_figures(
    fc_df: pd.DataFrame,
    cl_df: pd.DataFrame,
    rep_df: pd.DataFrame,
    example_traces: Dict[str, Any],
) -> Tuple[Path, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})

    # --- Figure 18: UVA/Padova N=30 Cross-Simulator + OpenAPS oref1 JSON Coupling ---
    fig18, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=220)
    fig18.suptitle(
        "External UVA/Padova (simglucose N=30: Child / Adolescent / Adult) & OpenAPS oref1 JSON Coupling Validation\n"
        "(Frozen 3,196 B IINTS v2 INT8 Trained Solely on 12 Adult OhioT1DM Subjects — Pre-Registered, clinical_use=False)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: +30m PISA Sensor-Compression MAE by Age Stratum
    ax = axes[0, 0]
    strata = ["child", "adolescent", "adult"]
    x = np.arange(len(strata))
    w = 0.26
    m_lin = [fc_df.loc[fc_df["age_group"] == s, "pisa_mae30_linear"].mean() for s in strata]
    m_frz = [fc_df.loc[fc_df["age_group"] == s, "pisa_mae30_v2_frozen"].mean() for s in strata]
    m_onl = [fc_df.loc[fc_df["age_group"] == s, "pisa_mae30_v2_online"].mean() for s in strata]
    ax.bar(x - w, m_lin, width=w, color="#94a3b8", label="Standard Linear (+30m)")
    ax.bar(x, m_frz, width=w, color="#0284c7", label="Frozen IINTS v2 (3,196 B)")
    ax.bar(x + w, m_onl, width=w, color="#0f766e", label="IINTS v2 + Quarantined Online")
    for idx_b, vals in enumerate((m_lin, m_frz, m_onl)):
        off = (idx_b - 1) * w
        for j, v in enumerate(vals):
            ax.text(x[j] + off, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Child (n=10)\n7–12 yr", "Adolescent (n=10)\n14–19 yr", "Adult (n=10)\n26–68 yr"])
    ax.set_ylabel("+30 min MAE During Nocturnal PISA (mg/dL)")
    ax.set_title("A. Cross-Age Forecasting Under −38 mg/dL PISA Compression")
    ax.legend(frameon=True, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Representative OpenAPS oref1 Nocturnal PISA + Rebound Trace (Standard vs v2 Guard)
    ax = axes[0, 1]
    t_hrs = (np.arange(288) * 5.0) / 60.0 + 6.0
    sl = slice(216, 284)  # 00:00 to 05:40 AM (hours 24..29.6)
    th = t_hrs[sl] - 24.0
    ax.axhspan(70, 180, color="#dcfce7", alpha=0.35, label="Target Range [70, 180]")
    ax.axhline(70, color="#dc2626", linestyle="--", linewidth=1.0)
    ax.plot(th, example_traces["std_true_bg"][sl], color="#dc2626", linewidth=2.0, label="True BG: Standard oref1")
    ax.plot(th, example_traces["v2_true_bg"][sl], color="#0f766e", linewidth=2.2, label="True BG: oref1 + IINTS v2 Guard")
    ax.plot(th, example_traces["std_cgm"][sl], color="#64748b", linestyle=":", linewidth=1.3, label="Corrupted Sensor CGM (PISA)")
    ax2 = ax.twinx()
    ax2.bar(th - 0.02, example_traces["std_smb"][sl], width=0.05, color="#ef4444", alpha=0.45, label="Std oref1 False UAM SMB (U)")
    ax2.bar(th + 0.02, example_traces["v2_smb"][sl], width=0.05, color="#14b8a6", alpha=0.75, label="v2-Guarded SMB (U)")
    ax2.set_ylabel("5-min SMB Pulse (U)", color="#475569")
    ax2.set_ylim(0, max(0.8, float(np.max(example_traces["std_smb"][sl])) * 2.2))
    ax.set_xlabel("Nocturnal Clock Time (Hours Past Midnight)")
    ax.set_ylabel("Glucose (mg/dL)")
    ax.set_title(f"B. OpenAPS oref1 Nocturnal PISA & Release ({example_traces['patient_name']})")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.3, frameon=True)
    ax.grid(alpha=0.22)

    # Panel C: OpenAPS UAM Discrimination (Post-PISA False SMB vs Real Unannounced Snack SMB)
    ax = axes[1, 0]
    sub_o_std = cl_df[cl_df["controller"] == "openaps_oref1_standard"]
    sub_o_v2 = cl_df[cl_df["controller"] == "openaps_oref1_v2_guarded"]
    cats = ["False Post-PISA\nRebound SMB (U)", "True Unannounced\nSnack SMB (U)", "False PISA\nZero-Temp Ticks"]
    v_std = [
        sub_o_std["post_pisa_rebound_smb_u"].mean(),
        sub_o_std["unannounced_snack_smb_u"].mean(),
        sub_o_std["false_pisa_shutoffs"].mean(),
    ]
    v_grd = [
        sub_o_v2["post_pisa_rebound_smb_u"].mean(),
        sub_o_v2["unannounced_snack_smb_u"].mean(),
        sub_o_v2["false_pisa_shutoffs"].mean(),
    ]
    xc = np.arange(len(cats))
    ax.bar(xc - 0.18, v_std, width=0.34, color="#e11d48", alpha=0.82, label="OpenAPS oref1 (Standard)")
    ax.bar(xc + 0.18, v_grd, width=0.34, color="#0d9488", alpha=0.90, label="OpenAPS oref1 + IINTS v2 Guard")
    for idx_b, vals in enumerate((v_std, v_grd)):
        off = -0.18 if idx_b == 0 else 0.18
        for j, v in enumerate(vals):
            ax.text(xc[j] + off, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Mean Per-Patient Count / Units (N=30)")
    ax.set_title("C. Mechanistic UAM vs Sensor-Rebound Discrimination (N=30)")
    ax.legend(frameon=True, fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Glycemic Risk Index (GRI, Lower = Better) Across All 3 Controller Families (N=30)
    ax = axes[1, 1]
    pairs = [
        ("openaps_oref1_standard", "openaps_oref1_v2_guarded", "OpenAPS oref1\nJSON Bridge"),
        ("tandem_ciq_standard", "tandem_ciq_v2_risk_aware", "Tandem Control-IQ\nEmulator"),
        ("research_meal_mpc_standard", "research_meal_mpc_v2_risk_aware", "Research Meal\nKalman MPC"),
    ]
    xp = np.arange(len(pairs))
    gri_c = [cl_df.loc[cl_df["controller"] == c, "gri"].mean() for c, _, _ in pairs]
    gri_t = [cl_df.loc[cl_df["controller"] == t, "gri"].mean() for _, t, _ in pairs]
    ax.bar(xp - 0.18, gri_c, width=0.34, color="#64748b", label="Without IINTS v2")
    ax.bar(xp + 0.18, gri_t, width=0.34, color="#0284c7", label="Coupled With IINTS v2 (3,196 B)")
    for idx_b, vals in enumerate((gri_c, gri_t)):
        off = -0.18 if idx_b == 0 else 0.18
        for j, v in enumerate(vals):
            ax.text(xp[j] + off, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, _, lbl in pairs])
    ax.set_ylim(0, max(max(gri_c), max(gri_t)) * 1.24)
    ax.set_ylabel("Glycemic Risk Index (GRI, Lower is Safer)")
    ax.set_title("D. Closed-Loop Glycemic Risk Index Across N=30 UVA/Padova VPs")
    ax.legend(frameon=True, fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)

    fig18.tight_layout(rect=[0, 0, 1, 0.94])
    f18_path = FIG_DIR / "fig18_uva_padova_30vp_and_openaps_coupling.png"
    fig18.savefig(f18_path)
    plt.close(fig18)

    # --- Figure 19: Counterfactual Clinical Digital-Twin Replay (N=36 Real Patients: AZT1D + HUPA + Shanghai) ---
    fig19, axes19 = plt.subplots(1, 3, figsize=(14.8, 5.4), dpi=220)
    fig19.suptitle(
        "Zero-Leakage Counterfactual Clinical Digital-Twin Replay Across N=36 Real T1D Patients (3 Continents)\n"
        "(12 AZT1D USA + 12 HUPA-UCM Spain + 12 ShanghaiT1DM China — Held-Out 24h Window, clinical_use=False)",
        fontsize=11.2,
        fontweight="bold",
        y=0.99,
    )

    cohorts = ["AZT1D_2025", "HUPA_UCM_2024", "SHANGHAI_T1DM_2023"]
    c_labels = ["AZT1D\n(USA, n=12)", "HUPA-UCM\n(Spain, n=12)", "ShanghaiT1DM\n(China, n=12)"]
    xc = np.arange(len(cohorts))

    # Panel A: TIR [70, 180]% by Cohort
    ax = axes19[0]
    w = 0.25
    for idx_a, (arm, col, lbl) in enumerate(
        [
            ("historical_clinical_reference", "#94a3b8", "Historical Clinical Care"),
            ("openaps_oref1_standard", "#f97316", "OpenAPS oref1 (Std)"),
            ("openaps_oref1_v2_guarded", "#0f766e", "OpenAPS oref1 + IINTS v2"),
        ]
    ):
        vals = [rep_df.loc[(rep_df["cohort"] == c) & (rep_df["arm"] == arm), "tir_70_180_pct"].mean() for c in cohorts]
        ax.bar(xc + (idx_a - 1) * w, vals, width=w, color=col, label=lbl)
        for j, v in enumerate(vals):
            ax.text(xc[j] + (idx_a - 1) * w, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=8.4)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Time in Range 70–180 mg/dL (%)")
    ax.set_title("A. Held-Out Clinical Day TIR (%)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Glycemic Risk Index (GRI) Across All N=36 Real Patients
    ax = axes19[1]
    arm_order = [
        ("historical_clinical_reference", "Historical\nReference", "#94a3b8"),
        ("openaps_oref1_standard", "oref1\nStandard", "#f97316"),
        ("openaps_oref1_v2_guarded", "oref1 +\nIINTS v2", "#0f766e"),
        ("whitebox_trajectory_standard", "Trajectory\nStandard", "#64748b"),
        ("whitebox_trajectory_v2_risk_aware", "Trajectory +\nIINTS v2", "#0284c7"),
    ]
    xa = np.arange(len(arm_order))
    gris = [rep_df.loc[rep_df["arm"] == a, "gri"].mean() for a, _, _ in arm_order]
    cols = [c for _, _, c in arm_order]
    ax.bar(xa, gris, width=0.56, color=cols)
    for j, v in enumerate(gris):
        ax.text(xa[j], v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl, _ in arm_order], fontsize=8.2)
    ax.set_ylim(0, max(gris) * 1.18)
    ax.set_ylabel("Mean Glycemic Risk Index (GRI, N=36)")
    ax.set_title("B. Counterfactual GRI Across N=36 Real Patients")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: TBR < 70% and False PISA Shutoffs Across N=36
    ax = axes19[2]
    tbrs = [rep_df.loc[rep_df["arm"] == a, "tbr_lt70_pct"].mean() for a, _, _ in arm_order[1:]]
    shutoffs = [rep_df.loc[rep_df["arm"] == a, "false_pisa_shutoffs"].mean() for a, _, _ in arm_order[1:]]
    xb = np.arange(4)
    ax.bar(xb - 0.18, tbrs, width=0.34, color="#e11d48", alpha=0.85, label="TBR < 70 mg/dL (%)")
    ax_r = ax.twinx()
    ax_r.bar(xb + 0.18, shutoffs, width=0.34, color="#475569", alpha=0.78, label="False PISA Shutoffs (ticks)")
    for j, v in enumerate(tbrs):
        ax.text(xb[j] - 0.18, v + 0.25, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.6, color="#9f1239")
    for j, v in enumerate(shutoffs):
        ax_r.text(xb[j] + 0.18, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, color="#1e293b")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl, _ in arm_order[1:]], fontsize=8.2)
    ax.set_ylim(0, max(tbrs) * 1.32)
    ax_r.set_ylim(0, max(shutoffs) * 1.32)
    ax.set_ylabel("Time Below Range < 70 mg/dL (%)", color="#be123c")
    ax_r.set_ylabel("False PISA Shutoffs / Day", color="#334155")
    ax.set_title("C. Hypoglycemia & Sensor-Fault Shutoffs (N=36)")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.6, frameon=True)
    ax.grid(axis="y", alpha=0.22)

    fig19.tight_layout(rect=[0, 0, 1, 0.91])
    f19_path = FIG_DIR / "fig19_counterfactual_clinical_twin_replay.png"
    fig19.savefig(f19_path)
    plt.close(fig19)
    return f18_path, f19_path


def main() -> None:
    proto = _verify_preregistration()
    print(f"[OK] Verified pre-registration SHA-256: {proto['_verified_protocol_sha256'][:16]}...")
    print(f"[OK] Verified frozen v2 weights SHA-256: {proto['_verified_weights_sha256'][:16]}...")

    uva_patients = list_uva_padova_patients()
    assert len(uva_patients) == 30
    workers = min(8, os.cpu_count() or 4)

    fc_csv = OUT_DIR / "uva_padova_30vp_forecasting_per_patient.csv"
    cl_csv = OUT_DIR / "uva_padova_30vp_closed_loop_per_patient.csv"
    if fc_csv.is_file() and cl_csv.is_file():
        print("[1/3] Loading completed N=30 UVA/Padova CSVs & reconstructing adult#003 trace...")
        fc_df = pd.read_csv(fc_csv)
        cl_df = pd.read_csv(cl_csv)
        idx_a3, prof_a3 = next((i, p) for i, p in enumerate(uva_patients) if p.patient_name == "adult#003")
        out_a3 = _uva_patient_worker((idx_a3, prof_a3))
        example_traces = out_a3["example_traces"] or {}
    else:
        print(f"[1/3] Running Arms 1A, 1B & 2 across N=30 UVA/Padova VPs (180 24h runs on {workers} workers)...")
        fc_rows: List[Dict[str, Any]] = []
        cl_rows: List[Dict[str, Any]] = []
        example_traces = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for out_u in pool.map(_uva_patient_worker, list(enumerate(uva_patients))):
                fc_rows.append(out_u["fc_row"])
                cl_rows.extend(out_u["cl_rows"])
                if out_u["example_traces"] is not None:
                    example_traces = out_u["example_traces"]

        fc_df = pd.DataFrame(fc_rows)
        cl_df = pd.DataFrame(cl_rows)
        fc_df.to_csv(fc_csv, index=False)
        cl_df.to_csv(cl_csv, index=False)
        print(f"      -> Saved {fc_csv.name} & {cl_csv.name} (N={len(fc_df)} patients, {len(cl_df)} runs).")

    print(f"[2/3] Running Arm 3: Zero-leakage ReplayTwin across N=36 real clinical T1D patients ({workers} workers)...")
    clinical_subjects = _load_36_real_clinical_patients()
    assert len(clinical_subjects) == 36, f"Expected 36 real clinical subjects, got {len(clinical_subjects)}"

    rep_rows: List[Dict[str, Any]] = []
    cal_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for out_c in pool.map(_clinical_replay_worker, clinical_subjects):
            cal_rows.append(out_c["cal"])
            rep_rows.extend(out_c["rows"])

    rep_df = pd.DataFrame(rep_rows)
    cal_df = pd.DataFrame(cal_rows)
    rep_csv = OUT_DIR / "replay_twin_36patients_counterfactual.csv"
    cal_csv = OUT_DIR / "replay_twin_36patients_calibration.csv"
    rep_df.to_csv(rep_csv, index=False)
    cal_df.to_csv(cal_csv, index=False)
    print(f"      -> Saved {rep_csv.name} & {cal_csv.name} (N={len(cal_df)} patients, {len(rep_df)} replays).")

    # --- Statistical Summaries (Paired Wilcoxon + Holm-Bonferroni + 2,000-Bootstrap 95% CIs) ---
    print("[4/4] Computing paired Wilcoxon + Holm-Bonferroni statistics and rendering figures...")

    # Arm 1A Forecasting paired tests (v2_online vs linear, and v2_online vs v2_frozen)
    fc_stats: Dict[str, Any] = {
        "overall_n30": {
            "mae30_linear_mean": round(float(fc_df["mae30_linear"].mean()), 3),
            "mae30_v2_frozen_mean": round(float(fc_df["mae30_v2_frozen"].mean()), 3),
            "mae30_v2_online_mean": round(float(fc_df["mae30_v2_online"].mean()), 3),
            "pisa_mae30_linear_mean": round(float(fc_df["pisa_mae30_linear"].mean()), 3),
            "pisa_mae30_v2_frozen_mean": round(float(fc_df["pisa_mae30_v2_frozen"].mean()), 3),
            "pisa_mae30_v2_online_mean": round(float(fc_df["pisa_mae30_v2_online"].mean()), 3),
            "pi90_cov_v2_frozen_pct": round(float(fc_df["pi90_cov_v2_frozen_pct"].mean()), 2),
            "pi90_cov_v2_online_pct": round(float(fc_df["pi90_cov_v2_online_pct"].mean()), 2),
            "paired_pisa_v2_online_vs_linear": _paired_wilcoxon_and_ci(
                (fc_df["pisa_mae30_v2_online"] - fc_df["pisa_mae30_linear"]).to_numpy()
            ),
            "paired_mae30_v2_online_vs_linear": _paired_wilcoxon_and_ci(
                (fc_df["mae30_v2_online"] - fc_df["mae30_linear"]).to_numpy()
            ),
            "paired_mae30_v2_online_vs_frozen": _paired_wilcoxon_and_ci(
                (fc_df["mae30_v2_online"] - fc_df["mae30_v2_frozen"]).to_numpy()
            ),
        },
        "by_age_group": {},
    }
    for grp in ("child", "adolescent", "adult"):
        sub = fc_df[fc_df["age_group"] == grp]
        fc_stats["by_age_group"][grp] = {
            "n": int(len(sub)),
            "mean_tdi_u_day": round(float(sub["tdi_u_day"].mean()), 2),
            "mean_tdd_rho": round(float(sub["mean_tdd_rho"].mean()), 4),
            "mae30_linear_mean": round(float(sub["mae30_linear"].mean()), 3),
            "mae30_v2_frozen_mean": round(float(sub["mae30_v2_frozen"].mean()), 3),
            "mae30_v2_online_mean": round(float(sub["mae30_v2_online"].mean()), 3),
            "pisa_mae30_linear_mean": round(float(sub["pisa_mae30_linear"].mean()), 3),
            "pisa_mae30_v2_frozen_mean": round(float(sub["pisa_mae30_v2_frozen"].mean()), 3),
            "pisa_mae30_v2_online_mean": round(float(sub["pisa_mae30_v2_online"].mean()), 3),
            "pi90_cov_v2_frozen_pct": round(float(sub["pi90_cov_v2_frozen_pct"].mean()), 2),
            "pi90_cov_v2_online_pct": round(float(sub["pi90_cov_v2_online_pct"].mean()), 2),
        }

    # Arm 1B & Arm 2 Closed-Loop Paired Tests across N=30
    cl_pairs = [
        ("openaps_oref1_wire", "openaps_oref1_standard", "openaps_oref1_v2_guarded"),
        ("tandem_control_iq", "tandem_ciq_standard", "tandem_ciq_v2_risk_aware"),
        ("research_meal_mpc", "research_meal_mpc_standard", "research_meal_mpc_v2_risk_aware"),
    ]
    cl_paired_list: List[Dict[str, Any]] = []
    raw_p_gri: List[float] = []
    for pair_id, ctrl_c, ctrl_t in cl_pairs:
        df_c = cl_df[cl_df["controller"] == ctrl_c].sort_values("patient_name").reset_index(drop=True)
        df_t = cl_df[cl_df["controller"] == ctrl_t].sort_values("patient_name").reset_index(drop=True)
        gri_test = _paired_wilcoxon_and_ci((df_t["gri"] - df_c["gri"]).to_numpy())
        tir_test = _paired_wilcoxon_and_ci((df_t["tir_70_180_pct"] - df_c["tir_70_180_pct"]).to_numpy())
        tbr_test = _paired_wilcoxon_and_ci((df_t["tbr_lt70_pct"] - df_c["tbr_lt70_pct"]).to_numpy())
        pisa_test = _paired_wilcoxon_and_ci((df_t["false_pisa_shutoffs"] - df_c["false_pisa_shutoffs"]).to_numpy())
        smb_reb_test = _paired_wilcoxon_and_ci((df_t["post_pisa_rebound_smb_u"] - df_c["post_pisa_rebound_smb_u"]).to_numpy())
        snack_test = _paired_wilcoxon_and_ci((df_t["unannounced_snack_smb_u"] - df_c["unannounced_snack_smb_u"]).to_numpy())
        raw_p_gri.append(gri_test["p_wilcoxon"])
        cl_paired_list.append(
            {
                "pair_id": pair_id,
                "control": ctrl_c,
                "treatment": ctrl_t,
                "control_means": {
                    "tir_70_180_pct": round(float(df_c["tir_70_180_pct"].mean()), 2),
                    "tbr_lt70_pct": round(float(df_c["tbr_lt70_pct"].mean()), 2),
                    "tbr_lt54_pct": round(float(df_c["tbr_lt54_pct"].mean()), 2),
                    "tar_gt180_pct": round(float(df_c["tar_gt180_pct"].mean()), 2),
                    "nocturnal_tbr_lt70_pct": round(float(df_c["nocturnal_tbr_lt70_pct"].mean()), 2),
                    "gri": round(float(df_c["gri"].mean()), 2),
                    "false_pisa_shutoffs": round(float(df_c["false_pisa_shutoffs"].mean()), 2),
                    "post_pisa_rebound_smb_u": round(float(df_c["post_pisa_rebound_smb_u"].mean()), 3),
                    "unannounced_snack_smb_u": round(float(df_c["unannounced_snack_smb_u"].mean()), 3),
                },
                "treatment_means": {
                    "tir_70_180_pct": round(float(df_t["tir_70_180_pct"].mean()), 2),
                    "tbr_lt70_pct": round(float(df_t["tbr_lt70_pct"].mean()), 2),
                    "tbr_lt54_pct": round(float(df_t["tbr_lt54_pct"].mean()), 2),
                    "tar_gt180_pct": round(float(df_t["tar_gt180_pct"].mean()), 2),
                    "nocturnal_tbr_lt70_pct": round(float(df_t["nocturnal_tbr_lt70_pct"].mean()), 2),
                    "gri": round(float(df_t["gri"].mean()), 2),
                    "false_pisa_shutoffs": round(float(df_t["false_pisa_shutoffs"].mean()), 2),
                    "post_pisa_rebound_smb_u": round(float(df_t["post_pisa_rebound_smb_u"].mean()), 3),
                    "unannounced_snack_smb_u": round(float(df_t["unannounced_snack_smb_u"].mean()), 3),
                },
                "paired_delta_gri": gri_test,
                "paired_delta_tir": tir_test,
                "paired_delta_tbr70": tbr_test,
                "paired_delta_false_pisa_shutoffs": pisa_test,
                "paired_delta_post_pisa_smb_u": smb_reb_test,
                "paired_delta_unannounced_snack_smb_u": snack_test,
            }
        )
    adj_p_gri = holm_bonferroni(raw_p_gri)
    for item, p_adj in zip(cl_paired_list, adj_p_gri):
        item["paired_delta_gri"]["p_holm_bonferroni"] = float(p_adj)

    # Arm 3 ReplayTwin Paired Tests across N=36 Real Patients
    rep_pairs = [
        ("openaps_oref1_real_replay", "openaps_oref1_standard", "openaps_oref1_v2_guarded"),
        ("whitebox_trajectory_real_replay", "whitebox_trajectory_standard", "whitebox_trajectory_v2_risk_aware"),
    ]
    rep_paired_list: List[Dict[str, Any]] = []
    raw_p_rep: List[float] = []
    for pair_id, arm_c, arm_t in rep_pairs:
        rc = rep_df[rep_df["arm"] == arm_c].sort_values(["cohort", "subject_id"]).reset_index(drop=True)
        rt = rep_df[rep_df["arm"] == arm_t].sort_values(["cohort", "subject_id"]).reset_index(drop=True)
        g_test = _paired_wilcoxon_and_ci((rt["gri"] - rc["gri"]).to_numpy())
        t_test = _paired_wilcoxon_and_ci((rt["tir_70_180_pct"] - rc["tir_70_180_pct"]).to_numpy())
        b_test = _paired_wilcoxon_and_ci((rt["tbr_lt70_pct"] - rc["tbr_lt70_pct"]).to_numpy())
        s_test = _paired_wilcoxon_and_ci((rt["false_pisa_shutoffs"] - rc["false_pisa_shutoffs"]).to_numpy())
        raw_p_rep.append(g_test["p_wilcoxon"])
        rep_paired_list.append(
            {
                "pair_id": pair_id,
                "control": arm_c,
                "treatment": arm_t,
                "control_means": {
                    "tir_70_180_pct": round(float(rc["tir_70_180_pct"].mean()), 2),
                    "tbr_lt70_pct": round(float(rc["tbr_lt70_pct"].mean()), 2),
                    "tbr_lt54_pct": round(float(rc["tbr_lt54_pct"].mean()), 2),
                    "gri": round(float(rc["gri"].mean()), 2),
                    "false_pisa_shutoffs": round(float(rc["false_pisa_shutoffs"].mean()), 2),
                    "post_pisa_6step_insulin_u": round(float(rc["post_pisa_6step_insulin_u"].mean()), 3),
                },
                "treatment_means": {
                    "tir_70_180_pct": round(float(rt["tir_70_180_pct"].mean()), 2),
                    "tbr_lt70_pct": round(float(rt["tbr_lt70_pct"].mean()), 2),
                    "tbr_lt54_pct": round(float(rt["tbr_lt54_pct"].mean()), 2),
                    "gri": round(float(rt["gri"].mean()), 2),
                    "false_pisa_shutoffs": round(float(rt["false_pisa_shutoffs"].mean()), 2),
                    "post_pisa_6step_insulin_u": round(float(rt["post_pisa_6step_insulin_u"].mean()), 3),
                },
                "paired_delta_gri": g_test,
                "paired_delta_tir": t_test,
                "paired_delta_tbr70": b_test,
                "paired_delta_false_pisa_shutoffs": s_test,
            }
        )
    for item, p_adj in zip(rep_paired_list, holm_bonferroni(raw_p_rep)):
        item["paired_delta_gri"]["p_holm_bonferroni"] = float(p_adj)

    hist_sub = rep_df[rep_df["arm"] == "historical_clinical_reference"]
    f18_path, f19_path = _render_figures(fc_df, cl_df, rep_df, example_traces)

    summary_payload = {
        "protocol_id": proto["protocol_id"],
        "verified_protocol_sha256": proto["_verified_protocol_sha256"],
        "verified_weights_sha256": proto["_verified_weights_sha256"],
        "clinical_use": False,
        "medical_device": False,
        "arm_1a_uva_padova_forecasting": fc_stats,
        "arm_1b_and_2_uva_padova_closed_loop_paired": cl_paired_list,
        "arm_3_replay_twin_real_36_patients": {
            "n_real_patients": 36,
            "cohorts": {"AZT1D_2025": 12, "HUPA_UCM_2024": 12, "SHANGHAI_T1DM_2023": 12},
            "calibration_rmse_mean_mgdl": round(float(cal_df["calibration_rmse_mgdl"].mean()), 2),
            "validation_rmse_mean_mgdl": round(float(cal_df["validation_rmse_mgdl"].mean()), 2),
            "max_historical_identity_rmse_mgdl": float(hist_sub["identity_deviation_rmse_mgdl"].max()),
            "historical_reference_means": {
                "tir_70_180_pct": round(float(hist_sub["tir_70_180_pct"].mean()), 2),
                "tbr_lt70_pct": round(float(hist_sub["tbr_lt70_pct"].mean()), 2),
                "gri": round(float(hist_sub["gri"].mean()), 2),
            },
            "paired_comparisons": rep_paired_list,
        },
        "figures": {
            "fig18": str(f18_path.relative_to(REPO_ROOT).as_posix()),
            "fig19": str(f19_path.relative_to(REPO_ROOT).as_posix()),
        },
    }

    sum_json = OUT_DIR / "validation_summary.json"
    sum_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    manifest = {
        "files": {
            p.name: _sha256(p)
            for p in sorted(OUT_DIR.glob("*"))
            if p.is_file() and p.name != "sha256_manifest.json"
        },
        "figures": {
            f18_path.name: _sha256(f18_path),
            f19_path.name: _sha256(f19_path),
        },
        "clinical_use": False,
        "medical_device": False,
    }
    (OUT_DIR / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[DONE] Saved validation_summary.json, CSVs, figures, and sha256_manifest.json.")


if __name__ == "__main__":
    main()
