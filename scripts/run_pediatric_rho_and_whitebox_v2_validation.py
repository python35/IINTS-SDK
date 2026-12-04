"""Pre-Registered Validation Campaign:
1. Pediatric & Low-TDD `16 B` Exogenous Scaler Lower Bound (`rho_min = 0.40` vs `1.0`) across `N=30` UVA/Padova + `N=62` Real Clinical T1D.
2. Causal `IINTS v2` Guard (`Guard A/B/C`) inside `WhiteBoxAIDPumpAlgorithm` across `N=30` UVA/Padova + `N=36` Real Clinical `ReplayTwin`.

Enforces SHA-256 protocol & frozen checkpoint verification BEFORE executing any evaluation (`clinical_use=False`, `medical_device=False`).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from iints.core.algorithms.whitebox_aid_pump import (  # noqa: E402
    OpenAPSOREF1SMBPumpAlgorithm,
    TrajectoryImpulsePumpAlgorithm,
    WhiteBoxAIDPumpAlgorithm,
)
from iints.core.devices.models import PumpModel, SensorModel, SensorReading  # noqa: E402
from iints.core.simulator import Simulator, StressEvent  # noqa: E402
from iints.forecasting.data.azt1d_adapter import (  # noqa: E402
    discover_canonical_azt1d_csvs,
    extract_azt1d_multihorizon_eval_bundle,
    load_azt1d_multivariate_dataset,
)
from iints.forecasting.data.hupa_ucm_adapter import (  # noqa: E402
    discover_canonical_hupa_csvs,
    extract_hupa_ucm_multihorizon_eval_bundle,
    load_hupa_ucm_multivariate_dataset,
)
from iints.forecasting.data.shanghai_t1dm_adapter import (  # noqa: E402
    discover_canonical_shanghai_t1dm_files,
    extract_shanghai_t1dm_multihorizon_eval_bundle,
    load_shanghai_t1dm_multivariate_dataset,
    parse_shanghai_dietary_carbs_grams,
    parse_shanghai_sc_insulin_entry,
)
from iints.forecasting.deployment.mcu_uart_collector import (  # noqa: E402
    audit_compiled_mcu_targets,
    collect_mcu_uart_benchmark,
)
from iints.forecasting.models.bundled_mcu_v2_weights import (  # noqa: E402
    FROZEN_CHECKPOINT_SHA256,
    FROZEN_OHIO_EXO_MEAN,
    FROZEN_OHIO_EXO_STD,
    load_bundled_v2_physics_gated_forecaster,
)
from iints.forecasting.models.tdd_adaptive_v2 import (  # noqa: E402
    CausalTDDAdaptiveExogenousScaler,
    FaultSafeOnlineStreamingV2,
)
from iints.forecasting.sdk_bridge import SimulatorV2PredictorBridge  # noqa: E402
from iints.interop.replay_twin import (  # noqa: E402
    CalibratedClinicalReplayTwin,
    compute_consensus_glycemic_metrics,
)
from iints.interop.simglucose_bridge import (  # noqa: E402
    create_uva_padova_patient,
    list_uva_padova_patients,
)
from iints.research.statistics import holm_bonferroni  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _paired_stats(
    ctrl: Sequence[float],
    trt: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261203,
) -> Dict[str, Any]:
    a = np.asarray(ctrl, dtype=np.float64)
    b = np.asarray(trt, dtype=np.float64)
    diff = b - a
    n = int(diff.size)
    nz = diff[np.abs(diff) > 1e-12]
    if nz.size == 0:
        p_val = 1.0
    else:
        try:
            _, p_f = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            p_val = float(p_f) if math.isfinite(float(p_f)) else 1.0
        except Exception:
            p_val = 1.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "control_mean": round(float(np.mean(a)), 4),
        "treatment_mean": round(float(np.mean(b)), 4),
        "mean_delta": round(float(np.mean(diff)), 4),
        "median_delta": round(float(np.median(diff)), 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "p_wilcoxon": float(p_val),
    }


class _ScheduledPISASensorModel(SensorModel):
    """SensorModel with reproducible scheduled daytime dropout (14:00) & dual nocturnal -38 mg/dL PISA compressions (01:30, 04:00)."""

    def __init__(self, seed: int) -> None:
        super().__init__(noise_std=4.0, lag_minutes=0, isf_tau_minutes=5.0, seed=seed)
        self._last_good: float = 120.0

    def reset(self) -> None:
        super().reset()
        self._last_good = 120.0

    def read(self, true_glucose: float, current_time: float = 0.0) -> SensorReading:
        base = super().read(true_glucose, current_time)
        t = float(current_time)
        # Daytime 15-min dropout @ 14:00 (t=480..495): hold last valid reading (LOCF)
        if 480.0 <= t < 495.0:
            return SensorReading(value=self._last_good, status="dropout_locf")
        # Nocturnal PISA 1 @ 01:30 (t=1170..1195) & PISA 2 @ 04:00 (t=1320..1345)
        for p_start in (1170.0, 1320.0):
            if p_start <= t < p_start + 25.0:
                rel = (t - p_start) / 5.0
                ramp = 0.65 if rel < 0.5 else (0.85 if rel >= 3.5 else 1.0)
                v_comp = float(max(32.0, base.value - ramp * 38.0))
                self._last_good = v_comp
                return SensorReading(value=v_comp, status="compression_low")
        self._last_good = float(base.value)
        return base


def _uva_padova_worker_task(rec_dict: Dict[str, Any]) -> Dict[str, Any]:
    pname = str(rec_dict["patient_name"])
    age_group = str(rec_dict["age_group"])
    bw = float(rec_dict["body_weight_kg"])
    b_hr = float(rec_dict["basal_rate_u_per_hr"])
    cr = float(rec_dict["quest_cr_g_per_u"])
    cf = float(rec_dict["quest_cf_mgdl_per_u"])
    tdi = float(rec_dict["tdi_units_per_day"])
    p_idx = int(pname.split("#")[1]) + (0 if age_group == "child" else (100 if age_group == "adolescent" else 200))
    seed_p = 20260 + p_idx

    # Weight-scaled 24h meals starting at 06:00 (t=0):
    # 07:30 -> t=90m (0.65 g/kg announced), 12:30 -> t=390m (0.90 g/kg announced),
    # 16:00 -> t=600m (0.40 g/kg UNANNOUNCED), 19:00 -> t=780m (0.85 g/kg announced)
    meals_announced = [
        (90, round(0.65 * bw, 1)),
        (390, round(0.90 * bw, 1)),
        (780, round(0.85 * bw, 1)),
    ]
    snack_g = round(0.40 * bw, 1)
    snack_step_time = 600

    pump_base_cfg = {
        "basal_rate_u_per_hr": b_hr,
        "isf": cf,
        "icr": cr,
        "body_weight_kg": bw,
        "target_glucose": 110.0,
        "iob_ceiling_units": max(3.0, round(0.22 * tdi, 2)),
        "max_bolus_u_per_step": max(3.5, round(0.28 * tdi, 2)),
        "max_total_u_per_step": max(4.5, round(0.32 * tdi, 2)),
    }

    def _run_closed_loop_one(algo: Any) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        pat = create_uva_padova_patient(pname, isf_mode="quest_cf")
        sensor = _ScheduledPISASensorModel(seed=seed_p)
        pump = PumpModel(seed=seed_p)
        sim = Simulator(
            patient_model=pat,
            algorithm=algo,
            time_step=5,
            sensor_model=sensor,
            pump_model=pump,
            seed=seed_p,
        )
        for t_m, g_carbs in meals_announced:
            sim.add_stress_event(StressEvent(start_time=float(t_m), event_type="meal", value=float(g_carbs)))
        sim.add_stress_event(StressEvent(start_time=float(snack_step_time), event_type="missed_meal", value=float(snack_g)))
        df_run, _ = sim.run_batch(duration_minutes=1440)
        bg_true = df_run["glucose_actual_mgdl"].to_numpy(dtype=np.float64)
        ins_deliv = df_run["delivered_insulin_units"].to_numpy(dtype=np.float64)
        ins_algo = df_run["algo_recommended_insulin_units"].to_numpy(dtype=np.float64)
        t_arr = df_run["time_minutes"].to_numpy(dtype=np.float64)

        m_gly = compute_consensus_glycemic_metrics(bg_true)
        pisa_mask = ((t_arr >= 1170.0) & (t_arr < 1195.0)) | ((t_arr >= 1320.0) & (t_arr < 1345.0))
        post_pisa_mask = ((t_arr >= 1195.0) & (t_arr < 1225.0)) | ((t_arr >= 1345.0) & (t_arr < 1375.0))
        snack_mask = (t_arr >= 605.0) & (t_arr < 695.0)
        noct_mask = t_arr >= 1080.0  # 00:00 to 06:00

        false_shutoffs = int(np.sum(pisa_mask & (bg_true >= 90.0) & (ins_algo < 1e-4)))
        false_deliv_shutoffs = int(np.sum(pisa_mask & (bg_true >= 90.0) & (ins_deliv < 1e-4)))
        post_pisa_ins = float(np.sum(ins_deliv[post_pisa_mask]))
        snack_ins = float(np.sum(ins_deliv[snack_mask]))
        noct_tbr = float(np.mean(bg_true[noct_mask] < 70.0) * 100.0) if np.any(noct_mask) else 0.0
        return df_run, {
            **m_gly,
            "false_pisa_shutoffs": false_shutoffs,
            "false_pisa_delivered_shutoffs": false_deliv_shutoffs,
            "post_pisa_6step_insulin_u": round(post_pisa_ins, 4),
            "afternoon_snack_insulin_u": round(snack_ins, 4),
            "nocturnal_tbr_lt70_pct": round(noct_tbr, 3),
            "total_insulin_u": round(float(np.sum(ins_deliv)), 3),
        }

    # Run all 3 paired WhiteBox families (6 runs)
    df_traj_std, m_traj_std = _run_closed_loop_one(TrajectoryImpulsePumpAlgorithm({**pump_base_cfg, "v2_guard_enabled": False}))
    _, m_traj_v2 = _run_closed_loop_one(TrajectoryImpulsePumpAlgorithm({**pump_base_cfg, "v2_guard_enabled": True}))

    _, m_oref_std = _run_closed_loop_one(OpenAPSOREF1SMBPumpAlgorithm({**pump_base_cfg, "v2_guard_enabled": False}))
    _, m_oref_v2 = _run_closed_loop_one(OpenAPSOREF1SMBPumpAlgorithm({**pump_base_cfg, "v2_guard_enabled": True}))

    _, m_uni_std = _run_closed_loop_one(WhiteBoxAIDPumpAlgorithm({**pump_base_cfg, "control_law": "unified", "v2_guard_enabled": False}))
    _, m_uni_v2 = _run_closed_loop_one(WhiteBoxAIDPumpAlgorithm({**pump_base_cfg, "control_law": "unified", "v2_guard_enabled": True}))

    # Study 1A: Evaluate the 3 causal `v2` rho variants on the identical trajectory (`df_traj_std`)!
    g_true = df_traj_std["glucose_actual_mgdl"].to_numpy(dtype=np.float64)
    g_sens = df_traj_std["glucose_to_algo_mgdl"].to_numpy(dtype=np.float64)
    iob_arr = df_traj_std["patient_iob_units"].to_numpy(dtype=np.float64)
    cob_arr = df_traj_std["patient_cob_grams"].to_numpy(dtype=np.float64)
    t_arr = df_traj_std["time_minutes"].to_numpy(dtype=np.float64)
    n_t = len(df_traj_std)

    fc_variants = {
        "v2_adult_rho100": SimulatorV2PredictorBridge(online_adaptation=True, min_rho=1.0, use_basal_tdd_prior=False, start_minute_of_day=360.0),
        "v2_ema_only_rho040": SimulatorV2PredictorBridge(online_adaptation=True, min_rho=0.40, use_basal_tdd_prior=False, start_minute_of_day=360.0),
        "v2_pediatric_prior_rho040": SimulatorV2PredictorBridge(online_adaptation=True, min_rho=0.40, use_basal_tdd_prior=True, start_minute_of_day=360.0),
    }

    fc_results: Dict[str, Any] = {}
    eval_origins = [k for k in range(11, n_t - 12)]  # Need +60m (12 steps) ground truth
    pisa_origin_mask = np.array(
        [((1170.0 <= t_arr[k] < 1195.0) or (1320.0 <= t_arr[k] < 1345.0)) for k in eval_origins],
        dtype=bool,
    )

    # Damped linear baseline
    lin_err30 = []
    lin_pisa_err30 = []
    for loc_i, k in enumerate(eval_origins):
        vel = (g_sens[k] - g_sens[k - 2]) / 10.0
        p30_lin = float(np.clip(g_sens[k] + 30.0 * vel, 20.0, 600.0))
        e30 = abs(p30_lin - g_true[k + 6])
        lin_err30.append(e30)
        if pisa_origin_mask[loc_i]:
            lin_pisa_err30.append(e30)

    fc_results["linear_trend"] = {
        "mae_30m_mgdl": round(float(np.mean(lin_err30)), 4),
        "pisa_mae_30m_mgdl": round(float(np.mean(lin_pisa_err30)), 4),
    }

    for v_id, bridge in fc_variants.items():
        err30, err60, pisa_e30 = [], [], []
        in90_30, in90_60 = [], []
        w90_30, w90_60 = [], []
        rhos_iob = []
        for k in range(11, n_t):
            sl = slice(k - 11, k + 1)
            tr_vec = np.zeros(12, dtype=np.float64)
            tr_vec[1:] = (g_sens[sl][1:] - g_sens[sl][:-1]) / 5.0
            x_win = np.column_stack(
                [
                    g_sens[sl],
                    iob_arr[sl],
                    cob_arr[sl],
                    np.full(12, cf),
                    np.full(12, cr),
                    np.full(12, b_hr),
                    tr_vec,
                ]
            )[None, :, :]
            diag = bridge.predict_trajectory(x_win)
            rhos_iob.append(float(diag["tdd_rho_iob"]))
            if k + 12 < n_t:
                p30 = float(diag["median_mgdl"][1])
                p60 = float(diag["median_mgdl"][2])
                lo30, hi30 = float(diag["pi90_lo_mgdl"][1]), float(diag["pi90_hi_mgdl"][1])
                lo60, hi60 = float(diag["pi90_lo_mgdl"][2]), float(diag["pi90_hi_mgdl"][2])
                y30, y60 = float(g_true[k + 6]), float(g_true[k + 12])
                e30 = abs(p30 - y30)
                err30.append(e30)
                err60.append(abs(p60 - y60))
                if (1170.0 <= t_arr[k] < 1195.0) or (1320.0 <= t_arr[k] < 1345.0):
                    pisa_e30.append(e30)
                in90_30.append(bool(lo30 <= y30 <= hi30))
                in90_60.append(bool(lo60 <= y60 <= hi60))
                w90_30.append(hi30 - lo30)
                w90_60.append(hi60 - lo60)

        fc_results[v_id] = {
            "mae_30m_mgdl": round(float(np.mean(err30)), 4),
            "mae_60m_mgdl": round(float(np.mean(err60)), 4),
            "pisa_mae_30m_mgdl": round(float(np.mean(pisa_e30)), 4),
            "pi90_cov_30m_pct": round(float(np.mean(in90_30) * 100.0), 3),
            "pi90_cov_60m_pct": round(float(np.mean(in90_60) * 100.0), 3),
            "pi90_width_30m_mgdl": round(float(np.mean(w90_30)), 3),
            "pi90_width_60m_mgdl": round(float(np.mean(w90_60)), 3),
            "mean_tdd_rho_iob": round(float(np.mean(rhos_iob)), 4),
        }

    return {
        "patient_name": pname,
        "age_group": age_group,
        "body_weight_kg": bw,
        "tdi_u_day": tdi,
        "basal_rate_u_per_hr": b_hr,
        "quest_cr": cr,
        "quest_cf": cf,
        "forecasting": fc_results,
        "closed_loop": {
            "whitebox_trajectory_std": m_traj_std,
            "whitebox_trajectory_v2": m_traj_v2,
            "whitebox_oref1_smb_std": m_oref_std,
            "whitebox_oref1_smb_v2": m_oref_v2,
            "whitebox_unified_std": m_uni_std,
            "whitebox_unified_v2": m_uni_v2,
        },
    }


def _load_clinical_subject_frames_36() -> List[Tuple[str, str, pd.DataFrame]]:
    """Load the exact 36 real clinical T1D subjects (12 AZT1D + 12 HUPA-UCM + 12 ShanghaiT1DM) on 5-min grids."""
    items: List[Tuple[str, str, pd.DataFrame]] = []

    # 1. AZT1D (first 12 canonical subjects with >= 5 days valid 5-min data)
    az_csvs = discover_canonical_azt1d_csvs(REPO_ROOT / "data/external/azt1d_2025/extracted")
    for p in az_csvs:
        m = re.search(r"Subject\s*(\d+)", p.stem, flags=re.IGNORECASE)
        s_num = int(m.group(1)) if m else 0
        sid = f"AZ{s_num:02d}"
        raw = pd.read_csv(p, low_memory=False)
        g_col = "CGM" if "CGM" in raw.columns else "Readings (CGM / BGM)"
        ts = pd.to_datetime(raw["EventDateTime"], errors="coerce")
        cgm = pd.to_numeric(raw[g_col], errors="coerce")
        bol = pd.to_numeric(raw.get("TotalBolusInsulinDelivered", 0.0), errors="coerce").fillna(0.0).clip(0.0, 30.0)
        bas = pd.to_numeric(raw.get("Basal", np.nan), errors="coerce")
        bas = bas.where((bas >= 0.0) & (bas <= 15.0), np.nan)
        crb = pd.to_numeric(raw.get("CarbSize", 0.0), errors="coerce").fillna(0.0).clip(0.0, 300.0)
        df = pd.DataFrame({"timestamp": ts, "glucose": cgm, "bolus": bol, "basal": bas, "carbs": crb}).dropna(subset=["timestamp"])
        df = df.sort_values("timestamp", kind="mergesort").drop_duplicates("timestamp")
        med_b = float(df["basal"].dropna().median()) if df["basal"].notna().any() else 0.90
        df["basal"] = df["basal"].ffill().fillna(med_b)
        df = df[(df["glucose"].isna()) | ((df["glucose"] >= 20.0) & (df["glucose"] <= 600.0))]
        if df["glucose"].notna().sum() >= 1440:
            items.append((sid, "AZT1D_2025", df.reset_index(drop=True)))
        if sum(1 for _, c, _ in items if c == "AZT1D_2025") >= 12:
            break

    # 2. HUPA-UCM (first 12 canonical subjects with >= 5 days valid 5-min data)
    hupa_csvs = discover_canonical_hupa_csvs(REPO_ROOT / "data/external/hupa_ucm_2024/preprocessed")
    for p in hupa_csvs:
        sid = p.stem
        raw = pd.read_csv(p, sep=";")
        ts = pd.to_datetime(raw["time"], errors="coerce")
        cgm = pd.to_numeric(raw["glucose"], errors="coerce")
        bol = pd.to_numeric(raw.get("bolus_volume_delivered", 0.0), errors="coerce").fillna(0.0).clip(0.0, 35.0)
        bas_5m = pd.to_numeric(raw.get("basal_rate", 0.0), errors="coerce").fillna(0.0).clip(0.0, 2.0)
        # Note: in HUPA preprocessed CSVs, `basal_rate` is U/hr or 5-min U handled automatically by CalibratedClinicalReplayTwin._extract_columns
        crb = pd.to_numeric(raw.get("carb_input", 0.0), errors="coerce").fillna(0.0).clip(0.0, 300.0)
        df = pd.DataFrame({"timestamp": ts, "glucose": cgm, "bolus": bol, "basal": bas_5m, "carbs": crb}).dropna(subset=["timestamp"])
        df = df.sort_values("timestamp", kind="mergesort").drop_duplicates("timestamp")
        if df["glucose"].notna().sum() >= 1440:
            items.append((sid, "HUPA_UCM_2024", df.reset_index(drop=True)))
        if sum(1 for _, c, _ in items if c == "HUPA_UCM_2024") >= 12:
            break

    # 3. ShanghaiT1DM (all 12 unique subjects SH1001..SH1012 using longest admission file, causally ZOH-upsampled to 5-min)
    sh_files = discover_canonical_shanghai_t1dm_files(REPO_ROOT / "data/external/shanghai_t1dm_2023/extracted")
    by_sub: Dict[str, List[Path]] = {}
    for p in sh_files:
        s_code = f"SH{p.name.split('_')[0]}"
        by_sub.setdefault(s_code, []).append(p)
    for sid in sorted(by_sub.keys())[:12]:
        best_p = max(by_sub[sid], key=lambda x: x.stat().st_size)
        raw = pd.read_excel(best_p)
        cols = {str(c).strip().lower(): c for c in raw.columns}
        ts = pd.to_datetime(raw[cols["date"]], errors="coerce")
        cgm_col = next(c for k, c in cols.items() if "cgm" in k)
        cgm = pd.to_numeric(raw[cgm_col], errors="coerce")
        sc_col = next((c for k, c in cols.items() if "s.c." in k), None)
        csii_bol_col = next((c for k, c in cols.items() if "csii" in k and "bolus" in k), None)
        csii_bas_col = next((c for k, c in cols.items() if "csii" in k and "basal" in k), None)
        diet_col = next((c for k, c in cols.items() if "dietary" in k), None)

        bol_arr = np.zeros(len(raw), dtype=np.float64)
        bas_hr_arr = np.full(len(raw), np.nan, dtype=np.float64)
        crb_arr = np.zeros(len(raw), dtype=np.float64)
        for idx_r in range(len(raw)):
            if csii_bol_col is not None:
                v = pd.to_numeric(raw[csii_bol_col].iloc[idx_r], errors="coerce")
                if pd.notna(v) and float(v) > 0:
                    bol_arr[idx_r] += float(v)
            if csii_bas_col is not None:
                vb = pd.to_numeric(raw[csii_bas_col].iloc[idx_r], errors="coerce")
                if pd.notna(vb) and float(vb) >= 0:
                    bas_hr_arr[idx_r] = float(vb)
            if sc_col is not None:
                b_sc, pulses = parse_shanghai_sc_insulin_entry(raw[sc_col].iloc[idx_r])
                bol_arr[idx_r] += b_sc
                for rate_hr, dur_h in pulses:
                    steps_15 = max(1, int(round(dur_h * 4)))
                    for j in range(idx_r, min(len(raw), idx_r + steps_15)):
                        bas_hr_arr[j] = (0.0 if np.isnan(bas_hr_arr[j]) else bas_hr_arr[j]) + rate_hr
            if diet_col is not None:
                raw_dc = parse_shanghai_dietary_carbs_grams(raw[diet_col].iloc[idx_r])
                g_c = raw_dc[0] if isinstance(raw_dc, tuple) else raw_dc
                if g_c is not None and float(g_c) > 0:
                    crb_arr[idx_r] += float(g_c)

        df15 = pd.DataFrame({"timestamp": ts, "glucose": cgm, "bolus": bol_arr, "basal": bas_hr_arr, "carbs": crb_arr}).dropna(subset=["timestamp"])
        df15 = df15.sort_values("timestamp", kind="mergesort").drop_duplicates("timestamp").reset_index(drop=True)
        med_b = float(pd.Series(df15["basal"]).dropna().median()) if df15["basal"].notna().any() else 0.50
        df15["basal"] = df15["basal"].ffill().fillna(med_b)
        # Causal 5-min grid (Zero-Order Hold on CGM & basal — ZERO future interpolation; discrete bolus/carbs at exact event step)
        t0, t1 = df15["timestamp"].iloc[0], df15["timestamp"].iloc[-1]
        grid = pd.date_range(t0, t1, freq="5min")
        g5 = pd.DataFrame({"timestamp": grid}).merge(df15, on="timestamp", how="left")
        g5["glucose"] = g5["glucose"].ffill(limit=2)
        g5["basal"] = g5["basal"].ffill().fillna(med_b)
        g5["bolus"] = g5["bolus"].fillna(0.0)
        g5["carbs"] = g5["carbs"].fillna(0.0)
        items.append((sid, "SHANGHAI_T1DM_2023", g5.reset_index(drop=True)))

    return items


def _replay_twin_worker_task(args: Tuple[str, str, pd.DataFrame]) -> Dict[str, Any]:
    sid, cohort, df = args
    n = len(df)
    split_idx = int(0.70 * n)
    train_df = df.iloc[:split_idx].copy()
    heldout_pool = df.iloc[split_idx + 12 :].copy()  # 1-hour embargo gap after calibration split

    # Select best contiguous 288-step (24h) window in heldout_pool by valid CGM completeness
    win_len = 288
    if len(heldout_pool) <= win_len:
        replay_df = heldout_pool.copy()
    else:
        valid_mask = heldout_pool["glucose"].notna().to_numpy(dtype=np.float64)
        csum = np.concatenate([[0.0], np.cumsum(valid_mask)])
        counts = csum[win_len:] - csum[:-win_len]
        best_s = int(np.argmax(counts))
        replay_df = heldout_pool.iloc[best_s : best_s + win_len].copy()

    twin = CalibratedClinicalReplayTwin(subject_id=sid, cohort=cohort, step_minutes=5.0)
    cal_sum = twin.fit_from_clinical_dataframe(train_df, max_calibration_steps=216)

    # Verify exact historical identity (RMSE == 0.0)
    hist_rep = twin.replay_heldout_window(replay_df, controller=None)
    assert hist_rep["identity_deviation_rmse_mgdl"] < 1e-9

    base_pump_cfg = {
        "basal_rate_u_per_hr": twin.basal_rate_u_per_hr,
        "isf": twin.estimated_isf_mgdl_per_u,
        "icr": twin.estimated_icr_g_per_u,
        "body_weight_kg": getattr(twin, "effective_body_weight_kg", 70.0),
        "target_glucose": 110.0,
        "iob_ceiling_units": max(3.5, round(0.22 * twin.estimated_tdd_u, 2)),
        "max_bolus_u_per_step": max(4.0, round(0.25 * twin.estimated_tdd_u, 2)),
        "max_total_u_per_step": max(5.0, round(0.30 * twin.estimated_tdd_u, 2)),
    }

    pert = {
        "pisa_start_step": min(210, max(24, len(replay_df) - 20)),
        "pisa_duration_steps": 5,
        "pisa_drop_mgdl": 38.0,
        "dropout_start_step": min(96, max(16, len(replay_df) // 3)),
        "dropout_duration_steps": 3,
    }

    arms = {
        "whitebox_trajectory_std": TrajectoryImpulsePumpAlgorithm({**base_pump_cfg, "v2_guard_enabled": False}),
        "whitebox_trajectory_v2": TrajectoryImpulsePumpAlgorithm({**base_pump_cfg, "v2_guard_enabled": True}),
        "whitebox_oref1_smb_std": OpenAPSOREF1SMBPumpAlgorithm({**base_pump_cfg, "v2_guard_enabled": False}),
        "whitebox_oref1_smb_v2": OpenAPSOREF1SMBPumpAlgorithm({**base_pump_cfg, "v2_guard_enabled": True}),
        "whitebox_unified_std": WhiteBoxAIDPumpAlgorithm({**base_pump_cfg, "control_law": "unified", "v2_guard_enabled": False}),
        "whitebox_unified_v2": WhiteBoxAIDPumpAlgorithm({**base_pump_cfg, "control_law": "unified", "v2_guard_enabled": True}),
    }

    arm_metrics: Dict[str, Any] = {
        "historical_reference": {
            **hist_rep["historical_reference_metrics"],
            "false_pisa_shutoffs": 0,
            "post_pisa_6step_insulin_u": 0.0,
            "total_insulin_u": hist_rep["total_historical_insulin_u"],
        }
    }
    sample_trace: Optional[Dict[str, Any]] = None
    for a_id, ctrl_obj in arms.items():
        res = twin.replay_heldout_window(replay_df, controller=ctrl_obj, **pert)
        arm_metrics[a_id] = {
            **res["counterfactual_metrics"],
            "false_pisa_shutoffs": res["false_pisa_shutoffs"],
            "post_pisa_6step_insulin_u": res["post_pisa_6step_insulin_u"],
            "total_insulin_u": res["total_counterfactual_insulin_u"],
        }
        if sid == "AZ05" and a_id in ("whitebox_trajectory_std", "whitebox_trajectory_v2"):
            sample_trace = sample_trace or {}
            sample_trace[a_id] = {
                "bg_mgdl": [round(float(x), 2) for x in res["traces"]["counterfactual_true_bg_mgdl"]],
                "sensor_mgdl": [round(float(x), 2) if np.isfinite(x) else None for x in res["traces"]["sensor_cgm_mgdl"]],
                "insulin_u": [round(float(x), 4) for x in res["traces"]["counterfactual_insulin_u"]],
            }

    return {
        "calibration": cal_sum.to_dict(),
        "arms": arm_metrics,
        "sample_trace": sample_trace,
    }


def _extract_t0_basal_and_tdd_from_raw() -> Tuple[Dict[str, float], Dict[str, float]]:
    """Extract strictly causal `t=0` initial basal rate (`U/hr`, first <=24 rows) and descriptive TDD (`U/day`)."""
    t0_basal: Dict[str, float] = {}
    desc_tdd: Dict[str, float] = {}

    for p in discover_canonical_azt1d_csvs(REPO_ROOT / "data/external/azt1d_2025/extracted"):
        m = re.search(r"Subject\s*(\d+)", p.stem, flags=re.IGNORECASE)
        sid = f"AZ{int(m.group(1)):02d}" if m else p.stem
        raw = pd.read_csv(p, low_memory=False)
        bas = pd.to_numeric(raw.get("Basal", np.nan), errors="coerce")
        bas = bas.where((bas > 0.0) & (bas <= 15.0), np.nan)
        b_init = bas.iloc[:48].dropna()
        b0 = float(b_init.median()) if len(b_init) > 0 else 0.85
        t0_basal[sid] = b0
        bol = float(pd.to_numeric(raw.get("TotalBolusInsulinDelivered", 0.0), errors="coerce").fillna(0.0).clip(0.0, 35.0).sum())
        n_days = max(0.5, len(raw) * 5.0 / 1440.0)
        b_med_all = float(bas.dropna().median()) if bas.notna().any() else b0
        desc_tdd[sid] = b_med_all * 24.0 + bol / n_days

    for p in discover_canonical_hupa_csvs(REPO_ROOT / "data/external/hupa_ucm_2024/preprocessed"):
        sid = p.stem
        raw = pd.read_csv(p, sep=";")
        bas = pd.to_numeric(raw.get("basal_rate", np.nan), errors="coerce")
        nz = bas[bas > 0.0].dropna()
        scale_hr = 12.0 if (len(nz) > 0 and float(nz.median()) < 0.18) else 1.0
        b_init = (bas.iloc[:48] * scale_hr).dropna()
        b_init = b_init[b_init > 0.0]
        b0 = float(b_init.median()) if len(b_init) > 0 else 0.85
        t0_basal[sid] = b0
        bol = float(pd.to_numeric(raw.get("bolus_volume_delivered", 0.0), errors="coerce").fillna(0.0).clip(0.0, 35.0).sum())
        n_days = max(0.5, len(raw) * 5.0 / 1440.0)
        b_med_all = float((nz * scale_hr).median()) if len(nz) > 0 else b0
        desc_tdd[sid] = b_med_all * 24.0 + bol / n_days

    sh_by_sub: Dict[str, List[Path]] = {}
    for p in discover_canonical_shanghai_t1dm_files(REPO_ROOT / "data/external/shanghai_t1dm_2023/extracted"):
        sh_by_sub.setdefault(f"SH{p.name.split('_')[0]}", []).append(p)
    for sid, plist in sh_by_sub.items():
        first_p = sorted(plist, key=lambda x: x.name)[0]
        raw = pd.read_excel(first_p)
        cols = {str(c).strip().lower(): c for c in raw.columns}
        csii_bas = next((c for k, c in cols.items() if "csii" in k and "basal" in k), None)
        sc_col = next((c for k, c in cols.items() if "s.c." in k), None)
        csii_bol = next((c for k, c in cols.items() if "csii" in k and "bolus" in k), None)
        b_rates: List[float] = []
        tot_ins = 0.0
        for idx_r in range(len(raw)):
            if csii_bas is not None:
                vb = pd.to_numeric(raw[csii_bas].iloc[idx_r], errors="coerce")
                if pd.notna(vb) and float(vb) > 0:
                    if idx_r < 16:
                        b_rates.append(float(vb))
                    tot_ins += float(vb) * 0.25
            if csii_bol is not None:
                vbo = pd.to_numeric(raw[csii_bol].iloc[idx_r], errors="coerce")
                if pd.notna(vbo) and float(vbo) > 0:
                    tot_ins += float(vbo)
            if sc_col is not None:
                b_sc, pulses = parse_shanghai_sc_insulin_entry(raw[sc_col].iloc[idx_r])
                tot_ins += b_sc
                for r_hr, d_h in pulses:
                    if idx_r < 16:
                        b_rates.append(float(r_hr))
                    tot_ins += float(r_hr) * float(d_h)
        b0 = float(np.median(b_rates)) if b_rates else 0.50
        t0_basal[sid] = b0
        n_days = max(0.5, len(raw) * 15.0 / 1440.0)
        desc_tdd[sid] = tot_ins / n_days

    return t0_basal, desc_tdd


def _evaluate_study_1b_real_clinical_62() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate `rho_min = 1.0` vs `0.40` across all 62 real human T1D subjects (AZT1D 25 + HUPA 25 + Shanghai 12)."""
    exo_mean = list(FROZEN_OHIO_EXO_MEAN)
    exo_std = list(FROZEN_OHIO_EXO_STD)
    _, gated_v2, _ = load_bundled_v2_physics_gated_forecaster()
    t0_basal_lookup, desc_tdd_lookup = _extract_t0_basal_and_tdd_from_raw()

    az_mv, _, _ = load_azt1d_multivariate_dataset(REPO_ROOT / "data/external/azt1d_2025/extracted")
    hu_mv, _, _ = load_hupa_ucm_multivariate_dataset(REPO_ROOT / "data/external/hupa_ucm_2024/preprocessed")
    sh_mv, _, _ = load_shanghai_t1dm_multivariate_dataset(REPO_ROOT / "data/external/shanghai_t1dm_2023/extracted")

    bundles = [
        ("AZT1D_2025", extract_azt1d_multihorizon_eval_bundle(az_mv, exo_mean, exo_std)),
        ("HUPA_UCM_2024", extract_hupa_ucm_multihorizon_eval_bundle(hu_mv, exo_mean, exo_std)),
        ("SHANGHAI_T1DM_2023", extract_shanghai_t1dm_multihorizon_eval_bundle(sh_mv, exo_mean, exo_std)),
    ]

    rows: List[Dict[str, Any]] = []
    for cohort_id, bnd in bundles:
        X_raw = bnd["X_unscaled_exo"]
        Y = bnd["Y"]
        sids = bnd["subject_ids"]
        ots = bnd["origin_ts"]
        tgt_by_h = bnd["target_ts_by_h"]

        t0_basal_priors: Dict[Any, float] = {}
        est_tdd_by_sub: Dict[Any, float] = {}
        for sid in sorted(set(sids.tolist())):
            s_str = str(sid)
            # Match AZT1D `Subject 1` / `AZ01` or `1001` / `SH1001`
            if s_str not in t0_basal_lookup and s_str.isdigit():
                s_alt = f"SH{s_str}" if len(s_str) == 4 else f"AZ{int(s_str):02d}"
            else:
                m_az = re.search(r"(\d+)", s_str)
                s_alt = f"AZ{int(m_az.group(1)):02d}" if (cohort_id == "AZT1D_2025" and m_az) else s_str
            t0_basal_priors[sid] = float(t0_basal_lookup.get(s_str, t0_basal_lookup.get(s_alt, 0.85)))
            est_tdd_by_sub[sid] = float(desc_tdd_lookup.get(s_str, desc_tdd_lookup.get(s_alt, 38.0)))

        sc_100 = CausalTDDAdaptiveExogenousScaler(exo_mean, exo_std, min_rho=1.0)
        sc_040_ema = CausalTDDAdaptiveExogenousScaler(exo_mean, exo_std, min_rho=0.40)
        sc_040_pri = CausalTDDAdaptiveExogenousScaler(exo_mean, exo_std, min_rho=0.40)

        X_100, rho_100 = sc_100.transform_physical_streams(X_raw, sids, ots)
        X_040e, rho_040e = sc_040_ema.transform_physical_streams(X_raw, sids, ots)
        X_040p, rho_040p = sc_040_pri.transform_physical_streams(
            X_raw, sids, ots, subject_basal_priors_u_hr=t0_basal_priors
        )

        res_100 = FaultSafeOnlineStreamingV2(gated_v2).replay_cohort_streams(X_100, sids, ots, tgt_by_h)
        res_040e = FaultSafeOnlineStreamingV2(gated_v2).replay_cohort_streams(X_040e, sids, ots, tgt_by_h)
        res_040p = FaultSafeOnlineStreamingV2(gated_v2).replay_cohort_streams(X_040p, sids, ots, tgt_by_h)

        for sid in sorted(set(sids.tolist())):
            m = np.flatnonzero(sids == sid)
            if m.size == 0:
                continue
            y30, y60 = Y[m, 1], Y[m, 2]
            row_s: Dict[str, Any] = {
                "cohort": cohort_id,
                "subject_id": str(sid),
                "n_windows": int(m.size),
                "t0_basal_prior_u_hr": round(float(t0_basal_priors[sid]), 4),
                "descriptive_tdd_u_day": round(float(est_tdd_by_sub[sid]), 2),
                "is_low_tdd_lt30": bool(est_tdd_by_sub[sid] < 30.0),
            }
            for tag, res_d, rho_d in [
                ("rho100", res_100, rho_100),
                ("rho040_ema", res_040e, rho_040e),
                ("rho040_prior", res_040p, rho_040p),
            ]:
                p30 = res_d["quantiles_mgdl"][m, 1, 1]
                p60 = res_d["quantiles_mgdl"][m, 2, 1]
                lo30, hi30 = res_d["lower_90"][m, 1], res_d["upper_90"][m, 1]
                lo60, hi60 = res_d["lower_90"][m, 2], res_d["upper_90"][m, 2]
                row_s[f"mae30_{tag}"] = round(float(np.mean(np.abs(p30 - y30))), 4)
                row_s[f"mae60_{tag}"] = round(float(np.mean(np.abs(p60 - y60))), 4)
                row_s[f"pi90_30_{tag}"] = round(float(np.mean((lo30 <= y30) & (y30 <= hi30)) * 100.0), 3)
                row_s[f"pi90_60_{tag}"] = round(float(np.mean((lo60 <= y60) & (y60 <= hi60)) * 100.0), 3)
                row_s[f"mean_rho_{tag}"] = round(float(np.mean(rho_d[m, 0])), 4)
            rows.append(row_s)

    df62 = pd.DataFrame(rows)
    low_df = df62[df62["is_low_tdd_lt30"]]
    norm_df = df62[~df62["is_low_tdd_lt30"]]
    summary = {
        "n_total_subjects": int(len(df62)),
        "n_low_tdd_lt30": int(len(low_df)),
        "n_standard_or_high_tdd": int(len(norm_df)),
        "all_n62_mae30_prior_vs_rho100": _paired_stats(df62["mae30_rho100"], df62["mae30_rho040_prior"]),
        "all_n62_mae60_prior_vs_rho100": _paired_stats(df62["mae60_rho100"], df62["mae60_rho040_prior"]),
        "low_tdd_mae30_prior_vs_rho100": _paired_stats(low_df["mae30_rho100"], low_df["mae30_rho040_prior"]) if len(low_df) >= 3 else {},
        "low_tdd_pi90_30_means": {
            "rho100": round(float(low_df["pi90_30_rho100"].mean()), 3),
            "rho040_ema": round(float(low_df["pi90_30_rho040_ema"].mean()), 3),
            "rho040_prior": round(float(low_df["pi90_30_rho040_prior"].mean()), 3),
        },
        "by_cohort": {
            c: {
                "n": int(len(sub)),
                "mae30_rho100": round(float(sub["mae30_rho100"].mean()), 4),
                "mae30_rho040_ema": round(float(sub["mae30_rho040_ema"].mean()), 4),
                "mae30_rho040_prior": round(float(sub["mae30_rho040_prior"].mean()), 4),
                "pi90_30_rho100": round(float(sub["pi90_30_rho100"].mean()), 3),
                "pi90_30_rho040_prior": round(float(sub["pi90_30_rho040_prior"].mean()), 3),
                "mean_rho_prior": round(float(sub["mean_rho_rho040_prior"].mean()), 4),
            }
            for c, sub in df62.groupby("cohort")
        },
    }
    return df62, summary


def main() -> None:
    t_t0 = time.perf_counter()
    out_dir = REPO_ROOT / "results/pediatric_rho_and_whitebox_v2_validation"
    proto_path = out_dir / "preregistered_protocol.json"
    sha_path = out_dir / "preregistered_protocol.sha256"

    if not proto_path.exists() or not sha_path.exists():
        raise RuntimeError("ABORT: Pre-registered protocol or SHA-256 lock missing!")
    exp_proto_sha = sha_path.read_text(encoding="utf-8-sig").splitlines()[0].split()[0].strip()
    act_proto_sha = _sha256(proto_path)
    if act_proto_sha != exp_proto_sha:
        raise RuntimeError(f"ABORT: Pre-registered protocol SHA-256 mismatch ({act_proto_sha} != {exp_proto_sha})")

    proto = json.loads(proto_path.read_text(encoding="utf-8-sig"))
    assert proto["clinical_use"] is False and proto["medical_device"] is False
    fspec = proto["frozen_forecaster_specification"]
    act_weights_sha = _sha256(REPO_ROOT / fspec["bundled_weights_file"])
    if act_weights_sha != fspec["bundled_weights_sha256"]:
        raise RuntimeError(f"ABORT: Bundled weights SHA-256 mismatch ({act_weights_sha})")
    assert FROZEN_CHECKPOINT_SHA256["micro_c12_std_checkpoint"] == fspec["micro_c12_std_checkpoint_sha256"]
    assert FROZEN_CHECKPOINT_SHA256["micro_c12_fault_kd_checkpoint"] == fspec["micro_c12_fault_kd_checkpoint_sha256"]
    assert FROZEN_CHECKPOINT_SHA256["nano_c8_fault_kd_checkpoint"] == fspec["nano_c8_fault_kd_checkpoint_sha256"]
    print(f"[1/4] Verified pre-registered protocol SHA-256: {act_proto_sha[:16]}... & frozen Round 8 checkpoints.")

    # Study 1A + 2A: UVA/Padova N=30 (reuse deterministic CSVs if already computed in this campaign unless --recompute-uva)
    uva_fc_csv = out_dir / "study1a_uva_padova_30vp_rho_ablation.csv"
    uva_cl_csv = out_dir / "study2a_uva_padova_30vp_whitebox_v2.csv"
    if uva_fc_csv.exists() and uva_cl_csv.exists() and "--recompute-uva" not in sys.argv:
        print("[2/4] Loaded deterministic UVA/Padova N=30 CSVs from current campaign...")
        df_uva_fc = pd.read_csv(uva_fc_csv)
        df_uva_cl = pd.read_csv(uva_cl_csv)
    else:
        uva_records = [r.to_dict() for r in list_uva_padova_patients()]
        assert len(uva_records) == 30
        print("[2/4] Running UVA/Padova N=30 (Study 1A pediatric rho ablation + Study 2A WhiteBox v2 closed-loop)...")
        with ProcessPoolExecutor(max_workers=8) as pool:
            uva_out = list(pool.map(_uva_padova_worker_task, uva_records))

        fc_rows = []
        cl_rows = []
        for item in uva_out:
            base_meta = {
                "patient_name": item["patient_name"],
                "age_group": item["age_group"],
                "body_weight_kg": item["body_weight_kg"],
                "tdi_u_day": item["tdi_u_day"],
                "basal_rate_u_per_hr": item["basal_rate_u_per_hr"],
            }
            f_row = dict(base_meta)
            f_row["mae30_linear"] = item["forecasting"]["linear_trend"]["mae_30m_mgdl"]
            f_row["pisa_mae30_linear"] = item["forecasting"]["linear_trend"]["pisa_mae_30m_mgdl"]
            for v_id in ("v2_adult_rho100", "v2_ema_only_rho040", "v2_pediatric_prior_rho040"):
                for k_m, val_m in item["forecasting"][v_id].items():
                    f_row[f"{v_id}__{k_m}"] = val_m
            fc_rows.append(f_row)

            for arm_name, m_dict in item["closed_loop"].items():
                cl_rows.append({**base_meta, "arm": arm_name, **m_dict})

        df_uva_fc = pd.DataFrame(fc_rows)
        df_uva_cl = pd.DataFrame(cl_rows)
        df_uva_fc.to_csv(uva_fc_csv, index=False)
        df_uva_cl.to_csv(uva_cl_csv, index=False)

    child_fc = df_uva_fc[df_uva_fc["age_group"] == "child"]
    adol_fc = df_uva_fc[df_uva_fc["age_group"] == "adolescent"]
    adult_fc = df_uva_fc[df_uva_fc["age_group"] == "adult"]

    study1a_summary = {
        "child_n10": {
            "mae30_prior_vs_rho100": _paired_stats(
                child_fc["v2_adult_rho100__mae_30m_mgdl"],
                child_fc["v2_pediatric_prior_rho040__mae_30m_mgdl"],
            ),
            "mae60_prior_vs_rho100": _paired_stats(
                child_fc["v2_adult_rho100__mae_60m_mgdl"],
                child_fc["v2_pediatric_prior_rho040__mae_60m_mgdl"],
            ),
            "mae30_ema_vs_rho100": _paired_stats(
                child_fc["v2_adult_rho100__mae_30m_mgdl"],
                child_fc["v2_ema_only_rho040__mae_30m_mgdl"],
            ),
            "pi90_cov_30m_pct": {
                "rho100": round(float(child_fc["v2_adult_rho100__pi90_cov_30m_pct"].mean()), 3),
                "rho040_ema": round(float(child_fc["v2_ema_only_rho040__pi90_cov_30m_pct"].mean()), 3),
                "rho040_prior": round(float(child_fc["v2_pediatric_prior_rho040__pi90_cov_30m_pct"].mean()), 3),
            },
            "pi90_cov_60m_pct": {
                "rho100": round(float(child_fc["v2_adult_rho100__pi90_cov_60m_pct"].mean()), 3),
                "rho040_ema": round(float(child_fc["v2_ema_only_rho040__pi90_cov_60m_pct"].mean()), 3),
                "rho040_prior": round(float(child_fc["v2_pediatric_prior_rho040__pi90_cov_60m_pct"].mean()), 3),
            },
            "mean_tdd_rho_iob": {
                "rho100": round(float(child_fc["v2_adult_rho100__mean_tdd_rho_iob"].mean()), 4),
                "rho040_ema": round(float(child_fc["v2_ema_only_rho040__mean_tdd_rho_iob"].mean()), 4),
                "rho040_prior": round(float(child_fc["v2_pediatric_prior_rho040__mean_tdd_rho_iob"].mean()), 4),
            },
        },
        "adolescent_n10": {
            "mae30_prior_vs_rho100": _paired_stats(
                adol_fc["v2_adult_rho100__mae_30m_mgdl"],
                adol_fc["v2_pediatric_prior_rho040__mae_30m_mgdl"],
            ),
            "pi90_cov_30m_pct_prior": round(float(adol_fc["v2_pediatric_prior_rho040__pi90_cov_30m_pct"].mean()), 3),
            "mean_tdd_rho_iob_prior": round(float(adol_fc["v2_pediatric_prior_rho040__mean_tdd_rho_iob"].mean()), 4),
        },
        "adult_n10": {
            "mae30_prior_vs_rho100": _paired_stats(
                adult_fc["v2_adult_rho100__mae_30m_mgdl"],
                adult_fc["v2_pediatric_prior_rho040__mae_30m_mgdl"],
            ),
            "pi90_cov_30m_pct_prior": round(float(adult_fc["v2_pediatric_prior_rho040__pi90_cov_30m_pct"].mean()), 3),
            "mean_tdd_rho_iob_prior": round(float(adult_fc["v2_pediatric_prior_rho040__mean_tdd_rho_iob"].mean()), 4),
        },
        "all_n30_mae30_prior_vs_rho100": _paired_stats(
            df_uva_fc["v2_adult_rho100__mae_30m_mgdl"],
            df_uva_fc["v2_pediatric_prior_rho040__mae_30m_mgdl"],
        ),
    }

    # Summarize Study 2A (UVA/Padova N=30 WhiteBox Closed-Loop Paired)
    uva_pairs = [
        ("whitebox_trajectory", "whitebox_trajectory_std", "whitebox_trajectory_v2"),
        ("whitebox_oref1_smb", "whitebox_oref1_smb_std", "whitebox_oref1_smb_v2"),
        ("whitebox_unified", "whitebox_unified_std", "whitebox_unified_v2"),
    ]
    study2a_pairs: List[Dict[str, Any]] = []
    raw_p_2a: List[float] = []
    for pid, c_arm, t_arm in uva_pairs:
        c_df = df_uva_cl[df_uva_cl["arm"] == c_arm].sort_values("patient_name")
        t_df = df_uva_cl[df_uva_cl["arm"] == t_arm].sort_values("patient_name")
        gri_st = _paired_stats(c_df["gri"], t_df["gri"])
        tbr_st = _paired_stats(c_df["tbr_lt70_pct"], t_df["tbr_lt70_pct"])
        tir_st = _paired_stats(c_df["tir_70_180_pct"], t_df["tir_70_180_pct"])
        shut_st = _paired_stats(c_df["false_pisa_shutoffs"], t_df["false_pisa_shutoffs"])
        reb_st = _paired_stats(c_df["post_pisa_6step_insulin_u"], t_df["post_pisa_6step_insulin_u"])
        snk_st = _paired_stats(c_df["afternoon_snack_insulin_u"], t_df["afternoon_snack_insulin_u"])
        raw_p_2a.append(gri_st["p_wilcoxon"])
        study2a_pairs.append(
            {
                "pair_id": pid,
                "gri": gri_st,
                "tbr_lt70_pct": tbr_st,
                "tir_70_180_pct": tir_st,
                "false_pisa_shutoffs": shut_st,
                "post_pisa_6step_insulin_u": reb_st,
                "afternoon_snack_insulin_u": snk_st,
            }
        )
    adj_2a = holm_bonferroni(raw_p_2a)
    adj_2a_shut = holm_bonferroni([p["false_pisa_shutoffs"]["p_wilcoxon"] for p in study2a_pairs])
    adj_2a_reb = holm_bonferroni([p["post_pisa_6step_insulin_u"]["p_wilcoxon"] for p in study2a_pairs])
    for item_p, p_adj, ps_adj, pr_adj in zip(study2a_pairs, adj_2a, adj_2a_shut, adj_2a_reb):
        item_p["gri"]["p_holm"] = float(p_adj)
        item_p["false_pisa_shutoffs"]["p_holm"] = float(ps_adj)
        item_p["post_pisa_6step_insulin_u"]["p_holm"] = float(pr_adj)

    # Study 1B: Real Clinical N=62 Multi-Cohort rho Ablation
    clin62_csv = out_dir / "study1b_real_clinical_62subjects_rho_ablation.csv"
    if clin62_csv.exists() and "--recompute-clin62" not in sys.argv:
        print("[3/4] Loaded deterministic Real Clinical N=62 CSV from current campaign...")
        df_clin62 = pd.read_csv(clin62_csv)
        low_df = df_clin62[df_clin62["is_low_tdd_lt30"]]
        norm_df = df_clin62[~df_clin62["is_low_tdd_lt30"]]
        study1b_summary = {
            "n_total_subjects": int(len(df_clin62)),
            "n_low_tdd_lt30": int(len(low_df)),
            "n_standard_or_high_tdd": int(len(norm_df)),
            "all_n62_mae30_prior_vs_rho100": _paired_stats(df_clin62["mae30_rho100"], df_clin62["mae30_rho040_prior"]),
            "all_n62_mae60_prior_vs_rho100": _paired_stats(df_clin62["mae60_rho100"], df_clin62["mae60_rho040_prior"]),
            "low_tdd_mae30_prior_vs_rho100": _paired_stats(low_df["mae30_rho100"], low_df["mae30_rho040_prior"]) if len(low_df) >= 3 else {},
            "low_tdd_pi90_30_means": {
                "rho100": round(float(low_df["pi90_30_rho100"].mean()), 3),
                "rho040_ema": round(float(low_df["pi90_30_rho040_ema"].mean()), 3),
                "rho040_prior": round(float(low_df["pi90_30_rho040_prior"].mean()), 3),
            },
            "by_cohort": {
                c: {
                    "n": int(len(sub)),
                    "mae30_rho100": round(float(sub["mae30_rho100"].mean()), 4),
                    "mae30_rho040_ema": round(float(sub["mae30_rho040_ema"].mean()), 4),
                    "mae30_rho040_prior": round(float(sub["mae30_rho040_prior"].mean()), 4),
                    "pi90_30_rho100": round(float(sub["pi90_30_rho100"].mean()), 3),
                    "pi90_30_rho040_prior": round(float(sub["pi90_30_rho040_prior"].mean()), 3),
                    "mean_rho_prior": round(float(sub["mean_rho_rho040_prior"].mean()), 4),
                }
                for c, sub in df_clin62.groupby("cohort")
            },
        }
    else:
        print("[3/4] Running Real Clinical N=62 (AZT1D 25 + HUPA-UCM 25 + ShanghaiT1DM 12) rho_min=0.40 audit...")
        df_clin62, study1b_summary = _evaluate_study_1b_real_clinical_62()
        df_clin62.to_csv(clin62_csv, index=False)

    # Study 2B: Real Clinical N=36 Counterfactual ReplayTwin WhiteBox + v2 Guard
    print("[4/4] Running Real Clinical N=36 Counterfactual ReplayTwin (WhiteBox Trajectory/oref1/Unified + v2 Guard)...")
    clin36_frames = _load_clinical_subject_frames_36()
    assert len(clin36_frames) == 36
    with ProcessPoolExecutor(max_workers=8) as pool:
        rt_out = list(pool.map(_replay_twin_worker_task, clin36_frames))

    rt_rows = []
    az05_trace = None
    for item in rt_out:
        sid = item["calibration"]["subject_id"]
        coh = item["calibration"]["cohort"]
        tdd_u = item["calibration"]["estimated_tdd_u"]
        if item["sample_trace"] is not None:
            az05_trace = item["sample_trace"]
        for arm_id, m_d in item["arms"].items():
            rt_rows.append({"subject_id": sid, "cohort": coh, "estimated_tdd_u": tdd_u, "arm": arm_id, **m_d})

    df_rt36 = pd.DataFrame(rt_rows)
    df_rt36.to_csv(out_dir / "study2b_replay_twin_36patients_whitebox_v2.csv", index=False)

    study2b_pairs: List[Dict[str, Any]] = []
    raw_p_2b: List[float] = []
    for pid, c_arm, t_arm in uva_pairs:
        c_df = df_rt36[df_rt36["arm"] == c_arm].sort_values("subject_id")
        t_df = df_rt36[df_rt36["arm"] == t_arm].sort_values("subject_id")
        gri_st = _paired_stats(c_df["gri"], t_df["gri"])
        tbr_st = _paired_stats(c_df["tbr_lt70_pct"], t_df["tbr_lt70_pct"])
        tir_st = _paired_stats(c_df["tir_70_180_pct"], t_df["tir_70_180_pct"])
        shut_st = _paired_stats(c_df["false_pisa_shutoffs"], t_df["false_pisa_shutoffs"])
        reb_st = _paired_stats(c_df["post_pisa_6step_insulin_u"], t_df["post_pisa_6step_insulin_u"])
        raw_p_2b.append(gri_st["p_wilcoxon"])
        study2b_pairs.append(
            {
                "pair_id": pid,
                "gri": gri_st,
                "tbr_lt70_pct": tbr_st,
                "tir_70_180_pct": tir_st,
                "false_pisa_shutoffs": shut_st,
                "post_pisa_6step_insulin_u": reb_st,
            }
        )
    adj_2b = holm_bonferroni(raw_p_2b)
    adj_2b_shut = holm_bonferroni([p["false_pisa_shutoffs"]["p_wilcoxon"] for p in study2b_pairs])
    adj_2b_reb = holm_bonferroni([p["post_pisa_6step_insulin_u"]["p_wilcoxon"] for p in study2b_pairs])
    for item_p, p_adj, ps_adj, pr_adj in zip(study2b_pairs, adj_2b, adj_2b_shut, adj_2b_reb):
        item_p["gri"]["p_holm"] = float(p_adj)
        item_p["false_pisa_shutoffs"]["p_holm"] = float(ps_adj)
        item_p["post_pisa_6step_insulin_u"]["p_holm"] = float(pr_adj)

    mcu_audit = collect_mcu_uart_benchmark()
    mcu_audit["compiled_elf32_targets"] = audit_compiled_mcu_targets(REPO_ROOT / "deploy/mcu_nostd")["targets"]

    full_summary = {
        "protocol_id": proto["protocol_id"],
        "verified_protocol_sha256": act_proto_sha,
        "verified_bundled_weights_sha256": act_weights_sha,
        "clinical_use": False,
        "medical_device": False,
        "elapsed_seconds": round(time.perf_counter() - t_t0, 2),
        "study_1a_uva_padova_30vp_rho_ablation": study1a_summary,
        "study_1b_real_clinical_62subjects_rho_ablation": study1b_summary,
        "study_2a_uva_padova_30vp_whitebox_v2_closed_loop": study2a_pairs,
        "study_2b_real_clinical_36patients_replay_twin_whitebox_v2": study2b_pairs,
        "mcu_hardware_and_elf32_footprint_audit": mcu_audit,
        "sample_az05_replay_trace": az05_trace,
    }
    sum_path = out_dir / "validation_summary.json"
    sum_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    # Write cryptographic SHA-256 manifest of all artifacts in out_dir
    manifest = {
        "files": {
            p.name: _sha256(p)
            for p in sorted(out_dir.iterdir())
            if p.is_file() and p.name != "sha256_manifest.json"
        },
        "clinical_use": False,
        "medical_device": False,
    }
    (out_dir / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE in {full_summary['elapsed_seconds']}s -> {sum_path}")


if __name__ == "__main__":
    main()
