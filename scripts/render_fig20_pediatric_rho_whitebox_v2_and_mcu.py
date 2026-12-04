"""Render Figure 20: Pediatric/Low-TDD `rho_min=0.40` Ablation, `WhiteBoxAIDPumpAlgorithm` Causal `v2` Guard
Across `N=30` UVA/Padova & `N=36` Real Clinical `ReplayTwin`, and Multi-Target Bare-Metal ELF32 Footprints.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = REPO_ROOT / "results/pediatric_rho_and_whitebox_v2_validation"
FIG_PATH = REPO_ROOT / "docs/neural_forecasting/figures/fig20_pediatric_rho_whitebox_v2_and_mcu_targets.png"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"p={p:.1e}"
    return f"p={p:.4f}"


def main() -> None:
    summary = json.loads((VAL_DIR / "validation_summary.json").read_text(encoding="utf-8"))
    df_uva_fc = pd.read_csv(VAL_DIR / "study1a_uva_padova_30vp_rho_ablation.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.4), dpi=220)
    fig.patch.set_facecolor("#FAFBFC")

    # ------------------------------------------------------------------
    # Panel A: Pediatric & Low-TDD rho_min=0.40 vs 1.0 (UVA/Padova + Real Clinical)
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    ax_a.set_facecolor("#FFFFFF")
    s1a = summary["study_1a_uva_padova_30vp_rho_ablation"]
    s1b = summary["study_1b_real_clinical_62subjects_rho_ablation"]

    groups = [
        "UVA Child\n(n=10, ~23 U/d)",
        "UVA Adolesc.\n(n=10, ~41 U/d)",
        "UVA Adult\n(n=10, ~54 U/d)",
        f"Real Low-TDD\n(n={s1b['n_low_tdd_lt30']}, <30 U/d)",
        f"All Real T1D\n(N={s1b['n_total_subjects']}, 3 cohorts)",
    ]
    mae_100 = [
        s1a["child_n10"]["mae30_prior_vs_rho100"]["control_mean"],
        s1a["adolescent_n10"]["mae30_prior_vs_rho100"]["control_mean"],
        s1a["adult_n10"]["mae30_prior_vs_rho100"]["control_mean"],
        s1b["low_tdd_mae30_prior_vs_rho100"].get("control_mean", 0.0),
        s1b["all_n62_mae30_prior_vs_rho100"]["control_mean"],
    ]
    mae_040 = [
        s1a["child_n10"]["mae30_prior_vs_rho100"]["treatment_mean"],
        s1a["adolescent_n10"]["mae30_prior_vs_rho100"]["treatment_mean"],
        s1a["adult_n10"]["mae30_prior_vs_rho100"]["treatment_mean"],
        s1b["low_tdd_mae30_prior_vs_rho100"].get("treatment_mean", 0.0),
        s1b["all_n62_mae30_prior_vs_rho100"]["treatment_mean"],
    ]
    x = np.arange(len(groups))
    w = 0.35
    b1 = ax_a.bar(x - w / 2, mae_100, width=w, color="#64748B", label="v2 Baseline (rho_min = 1.00)")
    b2 = ax_a.bar(x + w / 2, mae_040, width=w, color="#0284C7", label="v2 Pediatric-Aware (rho_min = 0.40 + t0 Basal Prior)")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax_a.text(rect.get_x() + rect.get_width() / 2, h + 0.22, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0)

    child_rho = s1a["child_n10"]["mean_tdd_rho_iob"]["rho040_prior"]
    child_p = s1a["child_n10"]["mae30_prior_vs_rho100"]["p_wilcoxon"]
    child_cov_old = s1a["child_n10"]["pi90_cov_30m_pct"]["rho100"]
    child_cov_new = s1a["child_n10"]["pi90_cov_30m_pct"]["rho040_prior"]
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(groups, fontsize=8.5)
    ax_a.set_ylabel("+30 min MAE vs True BG (mg/dL)  [lower = better]")
    ax_a.set_ylim(0, max(mae_100 + mae_040) * 1.24)
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)
    ax_a.legend(loc="upper right", frameon=True, fontsize=8.3)
    ax_a.set_title("A. 16 B TDD Scaler Lower Bound (rho_min = 0.40 vs 1.00)")
    ax_a.text(
        0.02,
        0.92,
        f"Child mean rho_IOB: 1.00 -> {child_rho:.2f} ({_fmt_p(child_p)})\n"
        f"Child +30m PI90 coverage: {child_cov_old:.1f}% -> {child_cov_new:.1f}%",
        transform=ax_a.transAxes,
        fontsize=8.3,
        va="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F0F9FF", "edgecolor": "#7DD3FC"},
    )
    del df_uva_fc

    # ------------------------------------------------------------------
    # Panel B: Study 2A — UVA/Padova (N=30) Post-PISA Rebound Surge & Shutoffs
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    ax_b.set_facecolor("#FFFFFF")
    s2a = summary["study_2a_uva_padova_30vp_whitebox_v2_closed_loop"]
    labels_2 = ["WhiteBox\nTrajectoryImpulse", "WhiteBox\noref1 DynISF+SMB", "WhiteBox\nUnified 6-Law"]
    reb_std_2a = [d["post_pisa_6step_insulin_u"]["control_mean"] for d in s2a]
    reb_v2_2a = [d["post_pisa_6step_insulin_u"]["treatment_mean"] for d in s2a]
    shut_std_2a = [d["false_pisa_shutoffs"]["control_mean"] for d in s2a]
    shut_v2_2a = [d["false_pisa_shutoffs"]["treatment_mean"] for d in s2a]

    xb = np.arange(len(labels_2))
    ax_b.bar(xb - w / 2, reb_std_2a, width=w, color="#DC2626", alpha=0.84, label="Standard WhiteBox Pump (Unguarded)")
    ax_b.bar(xb + w / 2, reb_v2_2a, width=w, color="#16A34A", alpha=0.90, label="WhiteBox + Causal IINTS v2 Guard (A/B/C)")
    for idx_i, d in enumerate(s2a):
        c_v = reb_std_2a[idx_i]
        t_v = reb_v2_2a[idx_i]
        ax_b.text(xb[idx_i] - w / 2, c_v + 0.03, f"{c_v:.2f} U", ha="center", va="bottom", fontsize=8.2)
        ax_b.text(xb[idx_i] + w / 2, t_v + 0.03, f"{t_v:.2f} U", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        y_top = max(c_v, t_v) + 0.16
        ax_b.text(
            xb[idx_i],
            y_top,
            f"Rebound U: {_fmt_p(d['post_pisa_6step_insulin_u']['p_holm'])} (Holm)\n"
            f"Shutoffs: {shut_std_2a[idx_i]:.1f} -> {shut_v2_2a[idx_i]:.1f} ({_fmt_p(d['false_pisa_shutoffs']['p_holm'])})\n"
            f"24h dGRI: {d['gri']['mean_delta']:+.2f} | Snack U preserved",
            ha="center",
            va="bottom",
            fontsize=7.7,
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F0FDF4", "edgecolor": "#86EFAC"},
        )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(labels_2)
    ax_b.set_ylabel("30-min Post-PISA Rebound Insulin (U)  [lower = safer]")
    ax_b.set_ylim(0, max(reb_std_2a) * 1.56)
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper right", frameon=True, fontsize=8.3)
    ax_b.set_title("B. UVA/Padova (N=30): Post-PISA Surge & False Shutoff Suppression")

    # ------------------------------------------------------------------
    # Panel C: Study 2B — Real Clinical ReplayTwin (N=36) Hypo TBR & Rebound Surge
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    ax_c.set_facecolor("#FFFFFF")
    s2b = summary["study_2b_real_clinical_36patients_replay_twin_whitebox_v2"]
    reb_std_2b = [d["post_pisa_6step_insulin_u"]["control_mean"] for d in s2b]
    reb_v2_2b = [d["post_pisa_6step_insulin_u"]["treatment_mean"] for d in s2b]
    shut_std_2b = [d["false_pisa_shutoffs"]["control_mean"] for d in s2b]
    shut_v2_2b = [d["false_pisa_shutoffs"]["treatment_mean"] for d in s2b]

    ax_c.bar(xb - w / 2, reb_std_2b, width=w, color="#EA580C", alpha=0.85, label="Standard WhiteBox Pump (ReplayTwin N=36)")
    ax_c.bar(xb + w / 2, reb_v2_2b, width=w, color="#0D9488", alpha=0.90, label="WhiteBox + Causal IINTS v2 Guard (ReplayTwin N=36)")
    for idx_i, d in enumerate(s2b):
        c_v = reb_std_2b[idx_i]
        t_v = reb_v2_2b[idx_i]
        ax_c.text(xb[idx_i] - w / 2, c_v + 0.03, f"{c_v:.2f} U", ha="center", va="bottom", fontsize=8.2)
        ax_c.text(xb[idx_i] + w / 2, t_v + 0.03, f"{t_v:.2f} U", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        y_top = max(c_v, t_v) + 0.14
        dtbr = d["tbr_lt70_pct"]["mean_delta"]
        ptbr = d["tbr_lt70_pct"]["p_wilcoxon"]
        ax_c.text(
            xb[idx_i],
            y_top,
            f"Rebound U: {_fmt_p(d['post_pisa_6step_insulin_u']['p_holm'])} (Holm)\n"
            f"Shutoffs: {shut_std_2b[idx_i]:.2f} -> {shut_v2_2b[idx_i]:.2f} ({_fmt_p(d['false_pisa_shutoffs']['p_holm'])})\n"
            f"dTBR<70: {dtbr:+.2f} pp ({_fmt_p(ptbr)}) | dGRI: {d['gri']['mean_delta']:+.2f}",
            ha="center",
            va="bottom",
            fontsize=7.7,
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#CCFBF1", "edgecolor": "#5EEAD4"},
        )
    ax_c.set_xticks(xb)
    ax_c.set_xticklabels(labels_2)
    ax_c.set_ylabel("Clinical ReplayTwin Post-PISA Insulin (U, N=36)")
    ax_c.set_ylim(0, max(reb_std_2b) * 1.58)
    ax_c.grid(axis="y", linestyle="--", alpha=0.35)
    ax_c.legend(loc="upper right", frameon=True, fontsize=8.3)
    ax_c.set_title("C. Real Clinical ReplayTwin (N=36): Fault Quarantine & TBR<70% Safety")

    # ------------------------------------------------------------------
    # Panel D: Cross-Compiled Bare-Metal ELF32 Footprints Across 3 MCU ISAs
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    ax_d.set_facecolor("#FFFFFF")
    t_map = summary["mcu_hardware_and_elf32_footprint_audit"]["compiled_elf32_targets"]
    isa_keys = ["thumbv7em-none-eabihf", "thumbv8m.main-none-eabihf", "riscv32imac-unknown-none-elf"]
    isa_labels = [
        "ARM Cortex-M4F\n(STM32L4 / nRF52840)",
        "ARM Cortex-M33F\n(STM32U5 / nRF5340)",
        "RISC-V RV32IMAC\n(ESP32-C3 / C6 soft-FP)",
    ]
    ro_kb = [t_map[k]["rodata_bytes"] / 1024.0 for k in isa_keys]
    tx_kb = [t_map[k]["text_bytes"] / 1024.0 for k in isa_keys]
    sram_kb = [4140.0 / 1024.0] * 3

    xd = np.arange(len(isa_labels))
    ax_d.bar(xd - 0.19, ro_kb, width=0.34, color="#3B82F6", label="Flash .rodata (3,196 B INT8 weights + consts)")
    ax_d.bar(xd - 0.19, tx_kb, bottom=ro_kb, width=0.34, color="#1D4ED8", label="Flash .text (#![no_std] Rust + C-ABI + DWT)")
    ax_d.bar(xd + 0.19, sram_kb, width=0.34, color="#F59E0B", label="Online Quarantined Static SRAM (4,140 B, 0 Heap)")

    for i in range(3):
        tot_fl = ro_kb[i] + tx_kb[i]
        ax_d.text(xd[i] - 0.19, tot_fl + 0.55, f"{tot_fl:.1f} KiB\nFlash", ha="center", va="bottom", fontsize=8.1, fontweight="bold")
        ax_d.text(xd[i] + 0.19, sram_kb[i] + 0.55, "4.04 KiB\nSRAM", ha="center", va="bottom", fontsize=8.1)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(isa_labels, fontsize=8.7)
    ax_d.set_ylabel("Compiled Memory Footprint (KiB)")
    ax_d.set_ylim(0, 34.5)
    ax_d.grid(axis="y", linestyle="--", alpha=0.35)
    ax_d.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax_d.set_title("D. Bare-Metal #![no_std] ELF32 Footprints Across 3 MCU Architectures")
    ax_d.text(
        0.98,
        0.96,
        "Physical Silicon Latency:\nPENDING_PHYSICAL_BOARD_CONNECTION\n(Cross-compile != silicon latency proof)",
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FEF3C7", "edgecolor": "#F59E0B"},
    )

    fig.suptitle(
        "IINTS Generation v2 Follow-Up Validation: Pediatric/Low-TDD Scaling (rho_min=0.40), WhiteBox AID Causal Guard, & Multi-ISA MCU Audit (clinical_use=False)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=220)
    plt.close(fig)
    print(f"Saved figure -> {FIG_PATH}")

    art_dir = Path(r"C:\Users\runeb\.gemini\antigravity\brain\dba28557-616b-41c8-b785-1a68beac1bf6")
    if art_dir.exists():
        shutil.copy2(FIG_PATH, art_dir / FIG_PATH.name)
        print(f"Copied figure to artifact dir -> {art_dir / FIG_PATH.name}")


if __name__ == "__main__":
    main()
