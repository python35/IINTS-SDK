"""Render 4-panel publication figure for Frozen External Validation on AZT1D (2025, N=25)."""

from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results" / "azt1d_external_validation"
OUT_FIG = REPO_ROOT / "docs" / "neural_forecasting" / "figures" / "fig13_azt1d_external_validation.png"


def main() -> None:
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    df_clean = pd.read_csv(RES_DIR / "azt1d_clean_multihorizon_summary.csv")
    df_subj = pd.read_csv(RES_DIR / "azt1d_per_participant_metrics_30m_60m.csv")
    df_fault = pd.read_csv(RES_DIR / "azt1d_natural_vs_synthetic_fault_benchmark.csv")
    df_ep = pd.read_csv(RES_DIR / "azt1d_episode_replay_pooled.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=180)
    fig.suptitle(
        "Frozen Zero-Shot External Validation on Official AZT1D Cohort (N=25 AID Patients, 287,358 Windows, 997.8 Patient-Days)\n"
        "Zero Retraining · Zero Scaler/CQR Recalibration · Zero Threshold Tuning · Pre-Clinical Research Only (clinical_use=False)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )

    colors = {
        "persistence": "#7f8c8d",
        "linear_trend_damped": "#c0392b",
        "iints_micro_c12_std": "#1f77b4",
        "iints_micro_c12_fault_kd": "#00897b",
        "iints_nano_c8_fault_kd": "#ef6c00",
    }
    labels = {
        "persistence": "Persistence (0 B)",
        "linear_trend_damped": "Damped Linear Trend",
        "iints_micro_c12_std": "Micro-C12 Std INT8 (1,964 B)",
        "iints_micro_c12_fault_kd": "Micro-C12 Fault-KD INT8 (1,964 B)",
        "iints_nano_c8_fault_kd": "Nano-C8 Fault-KD INT8 (1,216 B)",
    }

    # Panel A: Per-participant +30m MAE across all 25 AZT1D subjects
    ax = axes[0, 0]
    s30 = df_subj[df_subj["horizon_minutes"] == 30]
    p_pers = s30[s30["variant"] == "persistence"].sort_values("mae_mgdl")
    order_sids = p_pers["subject_id"].tolist()
    x_idx = np.arange(len(order_sids))

    for vkey, mk, sz in (
        ("persistence", "s", 28),
        ("iints_micro_c12_std", "o", 30),
        ("iints_micro_c12_fault_kd", "^", 30),
        ("iints_nano_c8_fault_kd", "D", 24),
    ):
        sub_v = s30[s30["variant"] == vkey].set_index("subject_id").loc[order_sids]
        ax.plot(
            x_idx,
            sub_v["mae_mgdl"].to_numpy(),
            marker=mk,
            markersize=4.8,
            linewidth=1.2,
            color=colors[vkey],
            label=labels[vkey],
            alpha=0.92,
        )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(order_sids, rotation=55, fontsize=7.8)
    ax.set_ylabel("+30 min MAE (mg/dL, lower is better)")
    ax.set_title("A. Per-Participant Clean +30m MAE (25/25 Improved, p = 5.96e-8)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(frameon=True, fontsize=8.0, loc="upper left")

    # Panel B: Natural Unmodified Sensor Issues vs Synthetically Superimposed Faults (+30m MAE)
    ax = axes[0, 1]
    cond_order = [
        ("N1_all_unmodified_azt1d_windows", "Unmodified\nAll (N=287k)"),
        ("N2_natural_high_roughness_rms_d2g_ge_15mgdl", "Natural\nRough (4.4k)"),
        ("N3_natural_spontaneous_vdip_rebound", "Natural\nV-Dip (3.2k)"),
        ("S_B1_synthetic_dropout_15m", "Synth\nDrop 15m"),
        ("S_E1_synthetic_pisa_dip_25mgdl", "Synth\nPISA -25"),
        ("S_E2_synthetic_pisa_severe_40mgdl", "Synth\nPISA -40"),
    ]
    bar_models = ["persistence", "iints_micro_c12_std", "iints_micro_c12_fault_kd", "iints_nano_c8_fault_kd"]
    w = 0.19
    xb = np.arange(len(cond_order))
    for i_m, vkey in enumerate(bar_models):
        vals = []
        for cid, _ in cond_order:
            r = df_fault[(df_fault["subset_id"] == cid) & (df_fault["variant"] == vkey)]
            vals.append(float(r["mae_30m_mgdl"].iloc[0]))
        ax.bar(xb + (i_m - 1.5) * w, vals, width=w, color=colors[vkey], label=labels[vkey], alpha=0.92)
    ax.axvline(2.5, color="#444444", linestyle="--", linewidth=1.0)
    ax.text(1.0, 41.5, "Measured Real Streams\n(0% Synthetic)", ha="center", fontsize=8.0, color="#333333")
    ax.text(4.1, 41.5, "Synthetically Superimposed\non Real AZT1D", ha="center", fontsize=8.0, color="#333333")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in cond_order], fontsize=8.2)
    ax.set_ylabel("+30 min MAE (mg/dL)")
    ax.set_ylim(0, 46)
    ax.set_title("B. Natural Real Sensor Anomalies vs. Synthetic Faults (+30m)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel C: Static Firmware PI90 Coverage Across Participants (+15/+30/+60/+90m)
    ax = axes[1, 0]
    s30_neural = s30[s30["variant"].isin(["iints_micro_c12_std", "iints_micro_c12_fault_kd", "iints_nano_c8_fault_kd"])]
    s60 = df_subj[(df_subj["horizon_minutes"] == 60) & (df_subj["variant"].isin(["iints_micro_c12_std", "iints_micro_c12_fault_kd", "iints_nano_c8_fault_kd"]))]

    positions = []
    box_data = []
    box_colors = []
    tick_pos = []
    tick_lbls = []
    pos_cur = 0.0
    for hor_lbl, df_h in (("+30 min", s30_neural), ("+60 min", s60)):
        center_start = pos_cur
        for vkey in ("iints_micro_c12_std", "iints_micro_c12_fault_kd", "iints_nano_c8_fault_kd"):
            covs = df_h[df_h["variant"] == vkey]["static_pi90_coverage_pct"].dropna().to_numpy()
            positions.append(pos_cur)
            box_data.append(covs)
            box_colors.append(colors[vkey])
            pos_cur += 0.85
        tick_pos.append(center_start + 0.85)
        tick_lbls.append(f"{hor_lbl}\n(N=25 subjects)")
        pos_cur += 0.7

    bp = ax.boxplot(box_data, positions=positions, widths=0.58, patch_artist=True, showfliers=True)
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    for med in bp["medians"]:
        med.set_color("#111111")
        med.set_linewidth(1.6)
    ax.axhline(90.0, color="#d32f2f", linestyle="--", linewidth=1.3, label="Nominal 90% Target (Zero AZT1D Recalibration)")
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbls, fontsize=9.0)
    ax.set_ylabel("Per-Participant Static Firmware PI90 Coverage (%)")
    ax.set_ylim(80.0, 99.0)
    ax.set_title("C. Frozen OhioT1DM Firmware CQR Coverage on Untouched AZT1D")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(frameon=True, fontsize=8.2, loc="lower right")

    # Panel D: Episode-Level Recall vs False Alarms / Day (Fixed Rules P>=0.50 & P>=0.35)
    ax = axes[1, 1]
    for env_id, env_lbl, ls, fill_alpha in (
        ("R1_real_unmodified_azt1d", "Real Unmodified AZT1D", "-", 1.0),
        ("S1_real_azt1d_plus_synthetic_nocturnal_pisa_35mgdl", "Real + Nocturnal PISA", "--", 0.55),
    ):
        sub_e = df_ep[df_ep["stream_environment"] == env_id]
        for vkey, mk in (
            ("iints_micro_c12_std", "o"),
            ("iints_micro_c12_fault_kd", "^"),
            ("iints_nano_c8_fault_kd", "D"),
            ("linear_trend_damped", "X"),
        ):
            v_rows = sub_e[sub_e["variant"] == vkey].sort_values("false_alarms_per_day")
            fa = v_rows["false_alarms_per_day"].to_numpy()
            rec = v_rows["episode_recall_lt70_pct"].to_numpy()
            lbl = f"{labels[vkey]} ({env_lbl})" if env_id == "R1_real_unmodified_azt1d" else None
            ax.plot(fa, rec, linestyle=ls, marker=mk, markersize=6.8, color=colors[vkey], alpha=fill_alpha, label=lbl)
            for _, rr in v_rows.iterrows():
                if vkey in ("iints_micro_c12_std", "iints_micro_c12_fault_kd") and env_id == "R1_real_unmodified_azt1d":
                    tag = "P≥0.50" if rr["fixed_threshold"] == 0.5 else "P≥0.35"
                    ax.annotate(
                        tag,
                        (rr["false_alarms_per_day"], rr["episode_recall_lt70_pct"]),
                        textcoords="offset points",
                        xytext=(6, -4),
                        fontsize=7.5,
                        color=colors[vkey],
                    )

    ax.set_xscale("log")
    ax.set_xlim(0.06, 10.0)
    ax.set_ylim(30.0, 103.0)
    ax.set_xlabel("False Alarms per Patient-Day (log scale, lower is better)")
    ax.set_ylabel("Pre-emptable <70 mg/dL Episode Recall (%)")
    ax.set_title("D. Continuous Episode Replay (497 <70 Episodes, Fixed Thresholds)")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(frameon=True, fontsize=7.6, loc="lower right")

    fig.tight_layout(rect=[0, 0.0, 1, 0.945])
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Saved figure to {OUT_FIG} ({OUT_FIG.stat().st_size} bytes)")

    art_copy = Path(r"C:\Users\runeb\.gemini\antigravity\brain\dba28557-616b-41c8-b785-1a68beac1bf6\fig13_azt1d_external_validation.png")
    if art_copy.parent.exists():
        shutil.copy2(OUT_FIG, art_copy)
        print(f"Copied figure to {art_copy}")


if __name__ == "__main__":
    main()
