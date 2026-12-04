"""Render 4-panel publication figure for Generation v2 across AZT1D (N=25) & Untouched HUPA-UCM (N=24/25)."""

from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
AZT_DIR = REPO_ROOT / "results" / "azt1d_v2_diagnostic_comparison"
HUPA_DIR = REPO_ROOT / "results" / "hupa_ucm_external_validation"
OUT_FIG = REPO_ROOT / "docs" / "neural_forecasting" / "figures" / "fig14_v2_tdd_physics_gated_azt1d_and_hupa_ucm.png"


def main() -> None:
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    azt_subj = pd.read_csv(AZT_DIR / "azt1d_diagnostic_per_participant_v1_vs_v2.csv")
    azt_clean = pd.read_csv(AZT_DIR / "azt1d_diagnostic_clean_multihorizon_v1_vs_v2.csv")
    hupa_clean = pd.read_csv(HUPA_DIR / "hupa_ucm_extval_clean_multihorizon_v1_vs_v2.csv")
    hupa_fault = pd.read_csv(HUPA_DIR / "hupa_ucm_extval_fault_benchmark_v1_vs_v2.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8), dpi=180)
    fig.suptitle(
        "Generation v2 (16 B Causal TDD Scaler + 3,196 B Physics-Gated INT8 + Fault-Quarantined Online Head)\n"
        "Verified Across AZT1D (Dexcom G6 / Control-IQ, N=25) & Untouched HUPA-UCM (FreeStyle Libre, N=24/25) · Pre-Clinical Only",
        fontsize=11.3,
        fontweight="bold",
        y=0.985,
    )

    colors = {
        "persistence": "#7f8c8d",
        "v1_micro_c12_std": "#1f77b4",
        "v1_micro_c12_fault_kd": "#26a69a",
        "v2_tdd_physics_gated_static": "#6a1b9a",
        "v2_tdd_physics_gated_online_quarantined": "#d84315",
    }
    labels = {
        "persistence": "Persistence (0 B)",
        "v1_micro_c12_std": "v1 Micro-C12 Std INT8 (1,964 B)",
        "v1_micro_c12_fault_kd": "v1 Micro-C12 Fault-KD INT8 (1,964 B)",
        "v2_tdd_physics_gated_static": "v2 TDD + Physics-Gated Static (3,196 B)",
        "v2_tdd_physics_gated_online_quarantined": "v2 TDD + Gated + Online Quarantined",
    }

    # Panel A: High-TDD Domain-Shift Fix on AZ01 (131 U/d) & AZ11 (143 U/d) (+60m MAE & PI90)
    ax = axes[0, 0]
    hi_sub = azt_subj[(azt_subj["horizon_minutes"] == 60) & (azt_subj["subject_id"].isin(["AZ01", "AZ11"]))]
    v_list_a = ["persistence", "v1_micro_c12_std", "v1_micro_c12_fault_kd", "v2_tdd_physics_gated_static", "v2_tdd_physics_gated_online_quarantined"]
    xa = np.arange(2)
    w = 0.15
    for idx_v, vk in enumerate(v_list_a):
        vals = [
            float(hi_sub[(hi_sub["subject_id"] == sid) & (hi_sub["variant"] == vk)]["mae_mgdl"].iloc[0])
            for sid in ("AZ01", "AZ11")
        ]
        bars = ax.bar(xa + (idx_v - 2.0) * w, vals, width=w, color=colors[vk], label=labels[vk], alpha=0.92)
        for b_rect in bars:
            ax.text(
                b_rect.get_x() + b_rect.get_width() / 2.0,
                b_rect.get_height() + 0.35,
                f"{b_rect.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
    ax.set_xticks(xa)
    ax.set_xticklabels(["AZ01 (131 U/day · v1 z=+15.0 → v2 z=+4.4)", "AZ11 (143 U/day · v1 PI90 83.6% → v2 90.0%)"], fontsize=8.5)
    ax.set_ylabel("+60 min MAE (mg/dL, lower is better)")
    ax.set_ylim(0, 36.5)
    ax.set_title("A. High-Dose Insulin Domain-Shift Fix on AZT1D (+60m)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(frameon=True, fontsize=7.6, loc="upper left")

    # Panel B: Untouched HUPA-UCM (Cohort 3) Clean Multi-Horizon MAE (+15, +30, +60, +90m)
    ax = axes[0, 1]
    hors = [15, 30, 60, 90]
    for vk, mk, lw in (
        ("persistence", "s", 1.5),
        ("v1_micro_c12_std", "o", 1.7),
        ("v1_micro_c12_fault_kd", "^", 1.7),
        ("v2_tdd_physics_gated_static", "D", 2.1),
        ("v2_tdd_physics_gated_online_quarantined", "*", 2.2),
    ):
        sub_h = hupa_clean[hupa_clean["variant"] == vk].sort_values("horizon_minutes")
        ax.plot(
            hors,
            sub_h["pooled_mae_mgdl"].to_numpy(),
            marker=mk,
            markersize=6.5 if mk != "*" else 8.5,
            linewidth=lw,
            color=colors[vk],
            label=labels[vk],
        )
    ax.set_xticks(hors)
    ax.set_xticklabels(["+15 min", "+30 min", "+60 min", "+90 min"])
    ax.set_ylabel("Pooled Clean MAE on HUPA-UCM (mg/dL)")
    ax.set_title("B. Untouched 3rd Cohort HUPA-UCM Clean Multi-Horizon (93.5k Windows)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(frameon=True, fontsize=7.6, loc="upper left")

    # Panel C: Untouched HUPA-UCM Natural vs Synthetic Sensor Faults (+30m MAE)
    ax = axes[1, 0]
    f_conds = [
        ("N1_all_unmodified_windows", "Unmodified\nAll (93.5k)"),
        ("N2_natural_high_roughness_gt15", "Natural\nRough (3.2k)"),
        ("N3_natural_spontaneous_vdip_rebound", "Natural\nV-Dip (669)"),
        ("S_B1_synthetic_dropout_15m", "Synth\nDrop 15m"),
        ("S_E1_synthetic_pisa_dip_25mgdl", "Synth\nPISA -25"),
        ("S_E2_synthetic_pisa_severe_40mgdl", "Synth\nPISA -40"),
    ]
    f_models = ["persistence", "v1_micro_c12_std", "v1_micro_c12_fault_kd", "v2_tdd_physics_gated_static"]
    xf = np.arange(len(f_conds))
    wf = 0.19
    for idx_m, vk in enumerate(f_models):
        vals = [
            float(hupa_fault[(hupa_fault["subset_id"] == cid) & (hupa_fault["variant"] == vk)]["mae_30m_mgdl"].iloc[0])
            for cid, _ in f_conds
        ]
        ax.bar(xf + (idx_m - 1.5) * wf, vals, width=wf, color=colors[vk], label=labels[vk], alpha=0.92)
    ax.axvline(2.5, color="#444444", linestyle="--", linewidth=1.0)
    ax.text(1.0, 41.5, "Measured Real FreeStyle\n(0% Synthetic)", ha="center", fontsize=8.0, color="#333333")
    ax.text(4.1, 41.5, "Synthetically Superimposed\non Real HUPA-UCM", ha="center", fontsize=8.0, color="#333333")
    ax.set_xticks(xf)
    ax.set_xticklabels([lbl for _, lbl in f_conds], fontsize=8.2)
    ax.set_ylim(0, 46)
    ax.set_ylabel("+30 min MAE (mg/dL)")
    ax.set_title("C. HUPA-UCM Natural Sensor Roughness/V-Dips vs. Synthetic Faults")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel D: Worst-Subject PI90 Coverage Floor Across All 25 AZT1D Participants (+30/+60/+90m)
    ax = axes[1, 1]
    cov_models = ["v1_micro_c12_std", "v1_micro_c12_fault_kd", "v2_tdd_physics_gated_static", "v2_tdd_physics_gated_online_quarantined"]
    xc = np.arange(3)
    wc = 0.18
    for idx_m, vk in enumerate(cov_models):
        sub_c = azt_clean[(azt_clean["variant"] == vk) & (azt_clean["horizon_minutes"].isin([30, 60, 90]))].sort_values("horizon_minutes")
        ax.bar(
            xc + (idx_m - 1.5) * wc,
            sub_c["pi90_subject_min_cov_pct"].to_numpy(),
            width=wc,
            color=colors[vk],
            label=labels[vk],
            alpha=0.92,
        )
    ax.axhline(90.0, color="#d32f2f", linestyle="--", linewidth=1.3, label="Nominal 90% Target")
    ax.set_xticks(xc)
    ax.set_xticklabels(["+30 min", "+60 min", "+90 min"])
    ax.set_ylim(80.0, 93.5)
    ax.set_ylabel("Worst-Participant PI90 Coverage (%) across N=25")
    ax.set_title("D. Worst-Subject PI90 Safety Floor (AZT1D N=25, Fault-Quarantined)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(frameon=True, fontsize=7.5, loc="lower right")

    fig.tight_layout(rect=[0, 0.0, 1, 0.942])
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Saved figure to {OUT_FIG} ({OUT_FIG.stat().st_size} bytes)")

    art_copy = Path(r"C:\Users\runeb\.gemini\antigravity\brain\dba28557-616b-41c8-b785-1a68beac1bf6\fig14_v2_tdd_physics_gated_azt1d_and_hupa_ucm.png")
    if art_copy.parent.exists():
        shutil.copy2(OUT_FIG, art_copy)
        print(f"Copied figure to {art_copy}")


if __name__ == "__main__":
    main()
