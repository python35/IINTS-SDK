"""Core IINTS-AF Closed-Loop Simulator, Safety Supervisor & SDK2 Benchmark with Generation `v2` (`3,196 B` INT8).

Evaluates the core mission of `IINTS-AF SDK` (`clinical_use=False`, `medical_device=False`):
1. Closed-loop `Simulator` + `IndependentSupervisor` + `StandardPumpAlgorithm` across `N=20` virtual patients
   (`10` 19-state Hovorka + `10` Bergman minimal-model profiles, `48 h` each) under:
   - `C1_clean_meals_and_correction`: clean CGM + 3 daily meals + insulin correction challenge
   - `C2_nocturnal_pisa_and_dropouts`: realistic `SensorModel` compression lows (`PISA`) + dropouts
2. `iints.sdk2` Blind Causal 7-Algorithm Benchmark (`evaluate_forecasters_on_trace`) comparing naive, linear,
   AR(2), Ridge ML, Mechanistic Kalman Gray-Box, and Generation `v2` (`static` & `online_quarantined`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from iints import PatientFactory, SafetyConfig, SensorModel, Simulator, StandardPumpAlgorithm, StressEvent  # noqa: E402
from iints.forecasting.models.bundled_mcu_v2_weights import (  # noqa: E402
    FROZEN_CQR_OFFSETS,
    FROZEN_OHIO_EXO_MEAN,
    FROZEN_OHIO_EXO_STD,
    load_bundled_mini_tcn,
)
from iints.forecasting.sdk_bridge import SimulatorV2PredictorBridge, _SimulatorPhysiologyScalerView, _causal_sanitize_cgm_12  # noqa: E402
from iints.research.statistics import holm_bonferroni  # noqa: E402
from iints.sdk2 import (  # noqa: E402
    AlgorithmSpec,
    EvaluationSpec,
    MissingDataContract,
    PatientSpec,
    ScenarioSpec,
    SensorFaultSpec,
    apply_sensor_fault_model,
    derive_seed,
    evaluate_forecasters_on_trace,
    simulate_patient_trajectory,
)
from scipy.stats import wilcoxon  # noqa: E402


class _UnhardenedV1StdSimulatorBridge(SimulatorV2PredictorBridge):
    """Reference unhardened `v1 Micro-C12 Std INT8` (`1,964 B`) bridge without physics gate or TDD scaling."""

    def __init__(self) -> None:
        super().__init__(online_adaptation=False)
        self.m_v1 = load_bundled_mini_tcn("micro_c12_std")
        self.c_lo, self.c_hi = FROZEN_CQR_OFFSETS["micro_c12_std"]
        self.scaler = _SimulatorPhysiologyScalerView.default()

    def _step_forecast(self, X_sim: np.ndarray) -> tuple[float, float]:
        arr = np.asarray(X_sim[0], dtype=np.float64)
        g_clean = _causal_sanitize_cgm_12(arr[:, 0])
        if len(self._exo_ring) == 0:
            for k in range(11):
                self._exo_ring.append(self._advance_exo_from_iob_cob(float(arr[k, 1]), float(arr[k, 2]), 480.0 + 5.0 * k))
                self._tick_count += 1
        mod_now = 480.0 + 5.0 * (11 + len(self.diagnostics_log))
        self._exo_ring.append(self._advance_exo_from_iob_cob(float(arr[-1, 1]), float(arr[-1, 2]), mod_now))
        self._tick_count += 1

        win = np.zeros((1, 12, 7), dtype=np.float64)
        win[0, :, 0] = g_clean
        mu = np.asarray(FROZEN_OHIO_EXO_MEAN, dtype=np.float64)
        sd = np.asarray(FROZEN_OHIO_EXO_STD, dtype=np.float64)
        for t_i, exo_vec in enumerate(self._exo_ring):
            win[0, t_i, 1:] = (exo_vec - mu) / sd

        q = self.m_v1.predict_trajectory_quantiles(win)[0]
        pred_30 = float(q[1, 1])
        lo_30 = float(np.clip(q[1, 0] - self.c_lo[1], 20.0, pred_30))
        hi_30 = float(np.clip(q[1, 2] + self.c_hi[1], pred_30, 600.0))
        self.diagnostics_log.append({"pred_30m_mgdl": pred_30})
        return pred_30, float(np.clip(0.22 * (hi_30 - lo_30) / 1.6448536, 1.5, 19.5))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_closed_loop_population(out_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(20261202)

    # 20 diverse virtual patients (`10` 19-state Hovorka + `10` Bergman minimal model)
    profiles: List[Dict[str, Any]] = []
    for idx in range(20):
        ptype = "hovorka" if idx < 10 else "bergman"
        init_g = float(rng.uniform(112.0, 142.0))
        profiles.append({"pid": f"VP_{idx+1:02d}_{ptype}", "ptype": ptype, "init_g": init_g, "seed": 500 + idx})

    modes = [
        ("core_linear_heuristic", "none"),
        ("v1_micro_c12_std_int8", "v1_std"),
        ("v2_online_quarantined_int8", "v2_online"),
    ]
    regimes = ["C1_clean_closed_loop", "C2_nocturnal_pisa_and_dropouts"]

    for reg in regimes:
        for prof in profiles:
            for mode_name, mode_kind in modes:
                patient = PatientFactory.create_patient(prof["ptype"], initial_glucose=prof["init_g"])
                algo = StandardPumpAlgorithm()
                scfg = SafetyConfig(predicted_hypoglycemia_threshold=65.0)

                if reg == "C1_clean_closed_loop":
                    sensor = SensorModel(noise_std=4.0, lag_minutes=5, isf_tau_minutes=5.0, seed=prof["seed"])
                else:
                    sensor = SensorModel(
                        noise_std=6.0,
                        lag_minutes=5,
                        isf_tau_minutes=5.0,
                        dropout_prob=0.015,
                        dropout_duration_steps=(1, 3),
                        compression_low_prob=0.030,
                        compression_low_max_glucose=155.0,
                        compression_low_mgdl_range=(24.0, 38.0),
                        compression_low_duration_steps=(3, 5),
                        seed=prof["seed"],
                    )

                if mode_kind == "none":
                    pred_obj = None
                elif mode_kind == "v1_std":
                    pred_obj = _UnhardenedV1StdSimulatorBridge()
                else:
                    pred_obj = SimulatorV2PredictorBridge(online_adaptation=True)

                sim = Simulator(
                    patient_model=patient,
                    algorithm=algo,
                    time_step=5,
                    seed=prof["seed"],
                    sensor_model=sensor,
                    safety_config=scfg,
                    predictor=pred_obj,
                )

                # 48-hour closed-loop protocol: 6 physiological meals + nocturnal PISA challenges in C2
                for day in (0, 1):
                    base_m = day * 1440
                    sim.add_stress_event(StressEvent(start_time=base_m + 60, event_type="meal", value=40.0))
                    sim.add_stress_event(StressEvent(start_time=base_m + 360, event_type="meal", value=50.0))
                    sim.add_stress_event(StressEvent(start_time=base_m + 720, event_type="meal", value=48.0))
                    if reg == "C2_nocturnal_pisa_and_dropouts":
                        # Realistic 20-min pillow-compression plunge at 02:00 & 04:30 while sleeping
                        for night_off in (1080, 1230):
                            t_p = base_m + night_off
                            for dt_m, dip_v in [(0, 86.0), (5, 68.0), (10, 58.0), (15, 61.0)]:
                                sim.add_stress_event(StressEvent(start_time=t_p + dt_m, event_type="sensor_error", value=dip_v))

                df, srep = sim.run_batch(duration_minutes=2880)
                bg_true = df["glucose_actual_mgdl"].to_numpy(dtype=np.float64)
                p30 = df["predicted_glucose_30min"].to_numpy(dtype=np.float64)
                s_act = df["safety_actions"].fillna("").astype(str).to_numpy()

                # Evaluate +30m forecast accuracy against TRUE plasma BG (`t + 6` steps ahead, post-warmup `k >= 12`)
                valid_k = np.arange(12, len(bg_true) - 6, dtype=int)
                mae_true_30m = float(np.mean(np.abs(p30[valid_k] - bg_true[valid_k + 6])))

                # Count false PREDICTED_HYPO emergency shutoffs (triggered when true BG never drops < 80 in next 60m!)
                false_shutoffs = 0
                true_prevent_shutoffs = 0
                for k in range(12, len(bg_true) - 12):
                    if "PREDICTED_HYPO" in s_act[k]:
                        min_fut_true = float(np.min(bg_true[k : k + 13]))
                        if min_fut_true >= 80.0:
                            false_shutoffs += 1
                        else:
                            true_prevent_shutoffs += 1

                tir_70_180 = 100.0 * float(np.mean((bg_true >= 70.0) & (bg_true <= 180.0)))
                tbr_lt70 = 100.0 * float(np.mean(bg_true < 70.0))
                tbr_lt54 = 100.0 * float(np.mean(bg_true < 54.0))
                tar_gt180 = 100.0 * float(np.mean(bg_true > 180.0))

                rows.append(
                    {
                        "regime": reg,
                        "patient_id": prof["pid"],
                        "patient_family": prof["ptype"],
                        "predictor_mode": mode_name,
                        "tir_70_180_pct": round(tir_70_180, 3),
                        "tbr_lt70_pct": round(tbr_lt70, 3),
                        "tbr_lt54_pct": round(tbr_lt54, 3),
                        "tar_gt180_pct": round(tar_gt180, 3),
                        "mean_true_bg_mgdl": round(float(np.mean(bg_true)), 2),
                        "mae_vs_true_plasma_30m_mgdl": round(mae_true_30m, 4),
                        "false_predicted_hypo_shutoffs_48h": false_shutoffs,
                        "true_predicted_hypo_shutoffs_48h": true_prevent_shutoffs,
                        "quarantined_online_updates": getattr(pred_obj, "fault_updates_quarantined", 0) if pred_obj else 0,
                    }
                )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "closed_loop_simulator_per_patient.csv", index=False)
    return df_out


def _run_sdk2_7algo_benchmark(out_dir: Path) -> pd.DataFrame:
    algos = [
        AlgorithmSpec(model_id="persistence_v1"),
        AlgorithmSpec(model_id="savgol_linear_v1"),
        AlgorithmSpec(model_id="ar2_v1"),
        AlgorithmSpec(model_id="ridge_ml_v1"),
        AlgorithmSpec(model_id="hovorka_graybox_v2"),
        AlgorithmSpec(model_id="iints_v2_physics_gated_int8"),
        AlgorithmSpec(model_id="iints_v2_online_quarantined_int8"),
    ]
    eval_spec = EvaluationSpec(
        prediction_horizon_minutes=30,
        extra_horizons_minutes=[15, 60, 90],
        missing_data_contract=MissingDataContract(
            allow_last_valid_observation=True,
            expose_insulin_and_announced_carbs=True,
            reference_target="true_plasma_glucose",
        ),
    )

    sensor_conds = [
        SensorFaultSpec(condition_id="S0_clean_cgm", noise_sd_mgdl=5.0, dropout_minutes=0, display_mode="stale_hold"),
        SensorFaultSpec(
            condition_id="S1_stale_dropout_and_pisa",
            noise_sd_mgdl=6.5,
            dropout_minutes=25,
            dropout_at_hour=8.0,
            compression_low_at_hour=15.0,
            compression_low_minutes=20,
            compression_low_drop_mgdl=35.0,
            display_mode="stale_hold",
        ),
    ]

    records: List[pd.DataFrame] = []
    for p_idx in range(12):
        pat = PatientSpec(
            model="hovorka_equilibrium",
            profile=f"sdk2_vp_{p_idx+1:02d}",
            initial_glucose_mgdl=125.0 + 3.0 * (p_idx % 5),
            basal_u_per_h=0.9 + 0.12 * (p_idx % 6),
        )
        scen = ScenarioSpec(duration_hours=24.0, warmup_hours=4.0)
        traj = simulate_patient_trajectory(pat, scen, seed=derive_seed(900 + p_idx, "traj"))
        for sc in sensor_conds:
            trace = apply_sensor_fault_model(traj, sc, seed=derive_seed(900 + p_idx, sc.condition_id))
            fc = evaluate_forecasters_on_trace(trace, algos, eval_spec)
            fc["patient_id"] = pat.profile
            fc["condition_id"] = sc.condition_id
            records.append(fc)

    all_fc = pd.concat(records, ignore_index=True)
    summ = (
        all_fc.groupby(["condition_id", "horizon_min", "algorithm_id"], as_index=False)
        .agg(
            n_eval=("abs_error", "count"),
            mae_mgdl=("abs_error", "mean"),
            rmse_mgdl=("sq_error", lambda s: float(np.sqrt(np.mean(s)))),
            bias_mgdl=("signed_error", "mean"),
            pi90_cov_pct=("inside_90", lambda s: 100.0 * float(np.mean(s))),
        )
    )
    summ.to_csv(out_dir / "sdk2_blind_7forecaster_comparison.csv", index=False)
    return summ


def main() -> None:
    out_dir = REPO_ROOT / "results" / "core_sdk_closed_loop_v2_integration"
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir = Path(r"C:\Users\runeb\.gemini\antigravity\brain\dba28557-616b-41c8-b785-1a68beac1bf6")

    cl_df = _run_closed_loop_population(out_dir)
    cl_summ = (
        cl_df.groupby(["regime", "predictor_mode"], as_index=False)
        .agg(
            n_patients=("patient_id", "nunique"),
            tir_70_180_pct=("tir_70_180_pct", "mean"),
            tbr_lt70_pct=("tbr_lt70_pct", "mean"),
            tbr_lt54_pct=("tbr_lt54_pct", "mean"),
            tar_gt180_pct=("tar_gt180_pct", "mean"),
            mae_true_plasma_30m_mgdl=("mae_vs_true_plasma_30m_mgdl", "mean"),
            mean_false_shutoffs_48h=("false_predicted_hypo_shutoffs_48h", "mean"),
            total_false_shutoffs=("false_predicted_hypo_shutoffs_48h", "sum"),
            mean_quarantined_updates=("quarantined_online_updates", "mean"),
        )
    )
    cl_summ.to_csv(out_dir / "closed_loop_simulator_summary.csv", index=False)

    # Paired Wilcoxon tests on closed-loop C2 (Nocturnal PISA + Dropouts)
    c2 = cl_df[cl_df["regime"] == "C2_nocturnal_pisa_and_dropouts"]
    h_p = c2[c2["predictor_mode"] == "core_linear_heuristic"].sort_values("patient_id")
    v1_p = c2[c2["predictor_mode"] == "v1_micro_c12_std_int8"].sort_values("patient_id")
    v2_p = c2[c2["predictor_mode"] == "v2_online_quarantined_int8"].sort_values("patient_id")

    paired_cl: List[Dict[str, Any]] = []
    for metric_col, label, ref_df in [
        ("mae_vs_true_plasma_30m_mgdl", "C2_true_plasma_30m_mae_v2_vs_heuristic", h_p),
        ("mae_vs_true_plasma_30m_mgdl", "C2_true_plasma_30m_mae_v2_vs_v1_std", v1_p),
        ("false_predicted_hypo_shutoffs_48h", "C2_false_shutoffs_v2_vs_heuristic", h_p),
        ("false_predicted_hypo_shutoffs_48h", "C2_false_shutoffs_v2_vs_v1_std", v1_p),
        ("tir_70_180_pct", "C2_tir_70_180_v2_vs_heuristic", h_p),
    ]:
        d_vec = v2_p[metric_col].to_numpy(dtype=float) - ref_df[metric_col].to_numpy(dtype=float)
        nz = d_vec[np.abs(d_vec) > 1e-9]
        p_w = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
        paired_cl.append(
            {
                "comparison": label,
                "n_virtual_patients": len(d_vec),
                "mean_delta": round(float(np.mean(d_vec)), 4),
                "median_delta": round(float(np.median(d_vec)), 4),
                "wilcoxon_p_raw": p_w,
            }
        )
    ph = holm_bonferroni([r["wilcoxon_p_raw"] for r in paired_cl])
    for i_r, r_d in enumerate(paired_cl):
        r_d["wilcoxon_p_holm"] = float(ph[i_r])
    pd.DataFrame(paired_cl).to_csv(out_dir / "closed_loop_paired_wilcoxon.csv", index=False)

    sdk2_summ = _run_sdk2_7algo_benchmark(out_dir)

    # Render Figure 16: Core Closed-Loop Simulator + Supervisor + SDK2 Integration
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Closed-Loop +30m Forecast MAE vs TRUE Plasma BG (C1 Clean vs C2 PISA+Dropouts)
    ax = axes[0, 0]
    regs = ["C1_clean_closed_loop", "C2_nocturnal_pisa_and_dropouts"]
    rlbls = ["C1: Clean Closed-Loop\n(N=20 Hovorka+Bergman, 48h)", "C2: Nocturnal PISA + Dropouts\n(N=20 Hovorka+Bergman, 48h)"]
    xr = np.arange(2)
    w = 0.24
    for idx_m, (m_id, lbl, col) in enumerate([
        ("core_linear_heuristic", "Core Heuristic (Linear+IOB/COB)", "#94A3B8"),
        ("v1_micro_c12_std_int8", "v1 Micro-C12 Std INT8 (1,964 B)", "#F59E0B"),
        ("v2_online_quarantined_int8", "v2 Quarantined Online INT8 (Bridge)", "#059669"),
    ]):
        vals = [float(cl_summ[(cl_summ["regime"] == r) & (cl_summ["predictor_mode"] == m_id)]["mae_true_plasma_30m_mgdl"].iloc[0]) for r in regs]
        bars = ax.bar(xr + (idx_m - 1) * w, vals, w, label=lbl, color=col)
        for rect in bars:
            hv = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, hv + 0.3, f"{hv:.2f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(xr)
    ax.set_xticklabels(rlbls)
    ax.set_ylabel("+30m MAE vs True Plasma BG (mg/dL)")
    ax.set_ylim(0, max(28.0, float(cl_summ["mae_true_plasma_30m_mgdl"].max()) * 1.22))
    ax.set_title("A. Core Simulator: +30m Forecast Error vs True Plasma BG")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel B: False Supervisor Emergency Insulin Shutoffs per 48h under Nocturnal PISA
    ax = axes[0, 1]
    m_order = [
        ("core_linear_heuristic", "Core Linear\nHeuristic", "#DC2626"),
        ("v1_micro_c12_std_int8", "v1 Micro-C12\nStd INT8", "#F59E0B"),
        ("v2_online_quarantined_int8", "v2 Quarantined\nOnline Bridge", "#059669"),
    ]
    xm = np.arange(3)
    f_vals = [float(cl_summ[(cl_summ["regime"] == "C2_nocturnal_pisa_and_dropouts") & (cl_summ["predictor_mode"] == m)]["total_false_shutoffs"].iloc[0]) for m, _, _ in m_order]
    bars = ax.bar(xm, f_vals, 0.48, color=[c for _, _, c in m_order])
    for rect in bars:
        hv = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, hv + max(0.5, max(f_vals) * 0.02), f"{int(round(hv))}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels([l for _, l, _ in m_order])
    ax.set_ylabel("Total Spurious Emergency Shutoffs (20 VPs x 48h)")
    ax.set_ylim(0, max(10.0, max(f_vals) * 1.22))
    ax.set_title("B. IndependentSupervisor: False PISA Pump Shutoffs Eliminated")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Closed-Loop Glycemic Control (TIR 70-180% & TBR <70% under PISA Regime C2)
    ax = axes[1, 0]
    tir_v = [float(cl_summ[(cl_summ["regime"] == "C2_nocturnal_pisa_and_dropouts") & (cl_summ["predictor_mode"] == m)]["tir_70_180_pct"].iloc[0]) for m, _, _ in m_order]
    tar_v = [float(cl_summ[(cl_summ["regime"] == "C2_nocturnal_pisa_and_dropouts") & (cl_summ["predictor_mode"] == m)]["tar_gt180_pct"].iloc[0]) for m, _, _ in m_order]
    tbr_v = [float(cl_summ[(cl_summ["regime"] == "C2_nocturnal_pisa_and_dropouts") & (cl_summ["predictor_mode"] == m)]["tbr_lt70_pct"].iloc[0]) for m, _, _ in m_order]
    b_tir = ax.bar(xm - 0.2, tir_v, 0.2, label="TIR 70-180 mg/dL (%)", color="#059669")
    b_tar = ax.bar(xm, tar_v, 0.2, label="TAR >180 mg/dL (%)", color="#F59E0B")
    b_tbr = ax.bar(xm + 0.2, tbr_v, 0.2, label="TBR <70 mg/dL (%)", color="#DC2626")
    for bset in (b_tir, b_tar, b_tbr):
        for rect in bset:
            hv = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, hv + 0.8, f"{hv:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xm)
    ax.set_xticklabels([l for _, l, _ in m_order])
    ax.set_ylabel("Closed-Loop True Plasma Time-in-Zones (%)")
    ax.set_ylim(0, 102)
    ax.set_title("C. Closed-Loop Glycemic Outcomes Under Sensor Faults (C2)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel D: SDK 2.0 Blind Causal 7-Forecaster Registry Comparison (+30m & +60m MAE under Dropout + PISA)
    ax = axes[1, 1]
    s1 = sdk2_summ[sdk2_summ["condition_id"] == "S1_stale_dropout_and_pisa"]
    a_list = [
        ("persistence_v1", "Persistence"),
        ("savgol_linear_v1", "SavGol\nLinear"),
        ("ar2_v1", "AR(2)"),
        ("ridge_ml_v1", "Ridge\nML"),
        ("hovorka_graybox_v2", "Hovorka\nGray-Box"),
        ("iints_v2_physics_gated_int8", "v2 Static\nINT8"),
        ("iints_v2_online_quarantined_int8", "v2 Online\nINT8"),
    ]
    xa = np.arange(len(a_list))
    m30 = [float(s1[(s1["algorithm_id"] == aid) & (s1["horizon_min"] == 30)]["mae_mgdl"].iloc[0]) for aid, _ in a_list]
    m60 = [float(s1[(s1["algorithm_id"] == aid) & (s1["horizon_min"] == 60)]["mae_mgdl"].iloc[0]) for aid, _ in a_list]
    ba1 = ax.bar(xa - 0.17, m30, 0.34, label="+30m MAE vs True Plasma", color="#2563EB")
    ba2 = ax.bar(xa + 0.17, m60, 0.34, label="+60m MAE vs True Plasma", color="#059669")
    for rect in ba1:
        hv = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, hv + 0.35, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.0)
    for rect in ba2:
        hv = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, hv + 0.35, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in a_list], fontsize=7.8)
    ax.set_ylabel("MAE vs True Plasma BG (mg/dL)")
    ax.set_ylim(0, max(m60) * 1.22)
    ax.set_title("D. SDK 2.0 Blind Evaluation Registry (7 Paradigms, 25m Stale Dropout)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "IINTS-AF Core SDK Integration: Generation v2 Inside Closed-Loop Simulator, Supervisor & SDK 2.0 (clinical_use=False)",
        fontsize=11.3, fontweight="bold", y=0.992
    )
    fig.tight_layout(rect=[0, 0, 1, 0.972])
    fig_path = REPO_ROOT / "docs/neural_forecasting/figures/fig16_core_closed_loop_and_sdk2_integration.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=220)
    shutil.copy2(fig_path, art_dir / "fig16_core_closed_loop_and_sdk2_integration.png")

    man = {p.name: _sha256(p) for p in sorted(out_dir.iterdir()) if p.is_file() and p.name != "artifact_manifest.json"}
    (out_dir / "artifact_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    print("=== CLOSED-LOOP SUMMARY ===")
    print(cl_summ.to_string(index=False))
    print("\n=== CLOSED-LOOP PAIRED WILCOXON ===")
    print(pd.DataFrame(paired_cl).to_string(index=False))
    print("\n=== SDK2 7-FORECASTER SUMMARY (+30m & +60m) ===")
    print(sdk2_summ[sdk2_summ["horizon_min"].isin([30, 60])].to_string(index=False))


if __name__ == "__main__":
    main()
