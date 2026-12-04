"""Live Multimodal Clinical T1D Curation (D1NAMO Photos + PEDAP Narratives) & Closed-Loop AlphaEvolve Study.

Runs three empirical experiments (`clinical_use=False`, `medical_device=False`):
1. **Experiment 1 (D1NAMO Blind Meal-Photo Vision Benchmark):**
   Evaluates multimodal vision (`analyze_meal_photo`) on 8 real Type 1 Diabetes patient meal photographs
   from `D1NAMO` (`001/food.csv` + `.jpg` images, hiding text labels) against dietitian ground-truth kcal.
2. **Experiment 2 (NEJM 2023 PEDAP Clinical Trial Device-Issue Benchmark):**
   Evaluates `triage_device_issue_note` blind on 12 stratified doctor-adjudicated `DevIssueCCNarrative`
   records from `PEDAPDeviceIssue.txt` across `Infusion Set`, `CGM Sensor`, `CGM Transmitter`, and `Insulin Pump`.
3. **Experiment 3 (Core SDK Closed-Loop `Skip Meal Bolus` + Nocturnal PISA Evolution & 18-VP UVa/Padova Validation):**
   Evolves `WhiteBoxAIDPumpAlgorithm` regime arbitration strictly on 4 `HovorkaPatientModel` `dev` profiles
   via `IINTS-Evolve` and validates **zero-shot** across 18 FDA-accepted `UVa/Padova` T1DMS virtual patients
   (6 children, 6 adolescents, 6 adults) under nocturnal PISA + unannounced meal (`Skip Meal Bolus`) stress.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from iints.api.base_algorithm import AlgorithmInput  # noqa: E402
from iints.core.algorithms.whitebox_aid_pump import WhiteBoxAIDPumpAlgorithm  # noqa: E402
from iints.core.patient.hovorka_model import HovorkaParameters, HovorkaPatientModel  # noqa: E402
from iints.interop.replay_twin import compute_consensus_glycemic_metrics  # noqa: E402
from iints.interop.simglucose_bridge import create_uva_padova_patient, list_uva_padova_patients  # noqa: E402
from iints.research.alpha_evolve import (  # noqa: E402
    EvaluationCascade,
    HybridEnsembleMutator,
    IINTSEvolveRunner,
    MAPElitesIslandDatabase,
    OllamaEvolveMutator,
    compile_sandboxed_function,
    enforce_vault_quarantine,
)
from iints.research.medgemma_bridge import LocalMedGemmaClient  # noqa: E402
from scripts.run_alpha_evolve_sdk_stress_and_improvement import (  # noqa: E402
    ClosedLoopArbitrationASTMutator,
    NocturnalPISAAndNoiseSensor,
    SEED_AID_ARBITRATION_CODE,
    _compute_gri,
    _paired_stats,
    _simulate_hovorka_dev_episode,
)

D_HUB = Path(r"D:\AI\data\data\open_clinical_t1d")
OUT_DIR = REPO_ROOT / "results" / "multimodal_clinical_and_closed_loop_experiments"
FIG_PATH = REPO_ROOT / "docs" / "neural_forecasting" / "figures" / "fig22_multimodal_clinical_and_closed_loop_evolve.png"


def _resolve_best_local_vision_or_med_client() -> Tuple[LocalMedGemmaClient, str, List[str], bool]:
    """Prefer `medgemma2` strictly if finished downloading; otherwise transparently report active Gemma 4 vision model."""
    probe = LocalMedGemmaClient(strict_medgemma2_only=False, timeout_seconds=180.0)
    installed = probe.list_installed_models()
    med2 = [m for m in installed if "medgemma2" in m.lower()]
    if med2:
        strict_client = LocalMedGemmaClient(model=med2[0], strict_medgemma2_only=True, timeout_seconds=180.0)
        return strict_client, med2[0], installed, True
    gemma_vis = [m for m in installed if "gemma" in m.lower()]
    chosen = gemma_vis[0] if gemma_vis else installed[0]
    explicit_client = LocalMedGemmaClient(model=chosen, strict_medgemma2_only=False, timeout_seconds=180.0)
    return explicit_client, chosen, installed, False


def run_exp1_d1namo_meal_photos(client: LocalMedGemmaClient) -> Dict[str, Any]:
    print("[EXP 1] Running blind multimodal vision meal evaluation on 8 real D1NAMO T1D food photographs...", flush=True)
    d001 = D_HUB / "d1namo_t1d_open" / "extracted" / "diabetes_subset_pictures-glucose-food-insulin" / "001"
    food_df = pd.read_csv(d001 / "food.csv")
    good_df = food_df[food_df["quality"].astype(str).str.contains("Good|Medium", case=False, na=False)].head(8)

    rows: List[Dict[str, Any]] = []
    gt_kcal, pred_kcal = [], []
    for _, row in good_df.iterrows():
        pic_name = str(row["picture"]).strip()
        matches = list(d001.rglob(pic_name))
        if not matches:
            continue
        img_path = matches[0]
        est = client.analyze_meal_photo(img_path)
        true_k = float(row["calories"])
        gt_kcal.append(true_k)
        pred_kcal.append(float(est.calories_kcal))
        rows.append(
            {
                "picture": pic_name,
                "ground_truth_description": str(row["description"]).strip(),
                "detected_dish_from_photo_only": est.detected_dish,
                "ground_truth_kcal": round(true_k, 1),
                "predicted_kcal": est.calories_kcal,
                "abs_error_kcal": round(abs(est.calories_kcal - true_k), 1),
                "predicted_carbs_g": est.carbs_g,
                "predicted_protein_g": est.protein_g,
                "predicted_fat_g": est.fat_g,
                "absorption_speed": est.absorption_speed,
                "suggested_tau_carb_min": est.suggested_tau_carb_min,
                "elapsed_s": est.elapsed_seconds,
            }
        )
        print(
            f"  [PHOTO {pic_name}] GT={row['description']!r} ({true_k:.0f} kcal) -> "
            f"Vision={est.detected_dish!r} ({est.calories_kcal:.0f} kcal, {est.carbs_g:.0f}g CHO, tau_G={est.suggested_tau_carb_min:.0f}m)",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(OUT_DIR / "d1namo_blind_meal_photo_vision.csv", index=False)
    r_p = float(pearsonr(gt_kcal, pred_kcal)[0]) if len(gt_kcal) >= 3 else 0.0
    r_s = float(spearmanr(gt_kcal, pred_kcal)[0]) if len(gt_kcal) >= 3 else 0.0
    mae_k = float(np.mean(np.abs(np.asarray(pred_kcal) - np.asarray(gt_kcal))))
    return {
        "n_photos_evaluated": len(rows),
        "mae_kcal": round(mae_k, 2),
        "pearson_r_kcal": round(r_p, 4),
        "spearman_rho_kcal": round(r_s, 4),
        "records": rows,
    }


def run_exp2_pedap_clinical_device_triage(client: LocalMedGemmaClient) -> Dict[str, Any]:
    print("[EXP 2] Running blind device-failure triage on 12 real NEJM 2023 PEDAP narratives...", flush=True)
    ped_root = D_HUB / "pedap_2025"
    di_path = next(ped_root.rglob("PEDAPDeviceIssue.txt"))
    di_df = pd.read_csv(di_path, sep="|")
    di_valid = di_df[di_df["DevIssueCCNarrative"].notna() & di_df["InvDevice"].notna()].copy()

    # Stratified sample across Infusion Set, CGM Sensor/Transmitter, and Insulin Pump
    sampled_parts: List[pd.DataFrame] = []
    for dev_type, k_take in [("Infusion Set", 5), ("CGM Sensor", 4), ("Insulin Pump", 3)]:
        sub = di_valid[di_valid["InvDevice"].astype(str).str.contains(dev_type, case=False, na=False)]
        if len(sub) > 0:
            sampled_parts.append(sub.head(k_take))
    sample_df = pd.concat(sampled_parts, ignore_index=True)

    # Expected broad device subsystem alignment (`infusion_set` vs `sensor` vs `pump`)
    def _subsystem_match(gt_device: str, pred_cat: str) -> bool:
        g = gt_device.lower()
        if "infusion" in g:
            return pred_cat in {"infusion_set_occlusion", "adhesive_or_site_skin"}
        if "sensor" in g or "transmitter" in g or "cgm" in g:
            return pred_cat in {"sensor_dropout_or_warmup", "pisa_sensor_compression", "adhesive_or_site_skin"}
        if "pump" in g:
            return pred_cat in {"pump_hardware_or_cartridge", "infusion_set_occlusion"}
        return True

    triage_rows: List[Dict[str, Any]] = []
    for _, r in sample_df.iterrows():
        narr = str(r["DevIssueCCNarrative"]).strip()
        gt_dev = str(r["InvDevice"]).strip()
        tr = client.triage_device_issue_note(narr)
        matched = _subsystem_match(gt_dev, tr.category)
        triage_rows.append(
            {
                "PtID": int(r["PtID"]),
                "gt_inv_device": gt_dev,
                "gt_issue_type": str(r.get("DevIssueType", "")),
                "predicted_category": tr.category,
                "simulator_stress_primitive": tr.recommended_simulator_stress_event,
                "severity": tr.severity,
                "subsystem_match": bool(matched),
                "elapsed_s": tr.elapsed_seconds,
                "narrative_excerpt": narr[:180],
            }
        )
        print(f"  [PEDAP PtID={int(r['PtID'])}] GT={gt_dev} -> Pred={tr.category} (match={matched})", flush=True)

    pd.DataFrame(triage_rows).to_csv(OUT_DIR / "pedap_blind_device_triage.csv", index=False)
    acc = 100.0 * float(np.mean([row["subsystem_match"] for row in triage_rows]))
    return {
        "n_narratives": len(triage_rows),
        "subsystem_alignment_accuracy_pct": round(acc, 2),
        "records": triage_rows,
    }


def run_exp3_closed_loop_evolve_and_uva_padova(active_model: str, is_strict_medgemma2: bool) -> Dict[str, Any]:
    print("[EXP 3.1] Evolving closed-loop AID regime arbitration on 4 quarantined Hovorka `dev` profiles...", flush=True)
    enforce_vault_quarantine(["synthetic_hovorka_closed_loop_dev"])

    dev_profiles = [
        (70.0, 0.85, 48.0, 11.0, 55.0, 301),
        (92.0, 1.35, 30.0, 8.0, 62.0, 302),
        (56.0, 0.60, 72.0, 15.0, 48.0, 303),
        (44.0, 0.48, 85.0, 18.0, 46.0, 305),
    ]
    seed_dev_runs = [_simulate_hovorka_dev_episode(*p, arb_fn=None) for p in dev_profiles]
    seed_tbr70 = float(np.mean([r["tbr70"] for r in seed_dev_runs]))
    seed_s1_tir = 0.5 * (seed_dev_runs[0]["tir"] + seed_dev_runs[2]["tir"])
    seed_s1_tbr70 = 0.5 * (seed_dev_runs[0]["tbr70"] + seed_dev_runs[2]["tbr70"])
    seed_s1_tbr54 = 0.5 * (seed_dev_runs[0]["tbr54"] + seed_dev_runs[2]["tbr54"])

    def _s0_arb(fn: Callable[..., Any], _code: str) -> Optional[str]:
        v_nom = np.array([145.0, 110.0, 1.2, 0.8, 0.0, 0.075, 45.0, 0.9, 0.95, 0.08, 0.09, 0.11, 0.12, 0.10, 0.1, 0.2, 0.25, 0.3], dtype=np.float64)
        v_nom.setflags(write=False)
        out = np.asarray(fn(v_nom), dtype=np.float64)
        if out.shape != (2,) or not np.all(np.isfinite(out)) or np.any(out < -1e-9):
            return f"Expected non-negative finite shape (2,), got {out}"
        if not np.array_equal(out, np.asarray(fn(v_nom), dtype=np.float64)):
            return "Non-deterministic arbitration output"
        v_low = np.array([64.0, 110.0, -1.8, 1.5, 0.0, 0.075, 45.0, -0.8, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        v_low.setflags(write=False)
        out_low = np.asarray(fn(v_low), dtype=np.float64)
        if out_low[1] > 0.02 or out_low[0] > 0.08:
            return f"Failed low-glucose safety monotonicity proof: {out_low}"
        v_nan = v_nom.copy()
        v_nan[0] = np.nan
        v_nan[7] = np.inf
        v_nan.setflags(write=False)
        out_nan = np.asarray(fn(v_nan), dtype=np.float64)
        if out_nan.shape != (2,) or not np.all(np.isfinite(out_nan)):
            return "Failed NaN/Inf immunity"
        return None

    def _s1_arb(fn: Callable[..., Any]) -> Tuple[bool, float, Dict[str, Any]]:
        r0 = _simulate_hovorka_dev_episode(*dev_profiles[0], arb_fn=fn)
        r2 = _simulate_hovorka_dev_episode(*dev_profiles[2], arb_fn=fn)
        mtir = 0.5 * (r0["tir"] + r2["tir"])
        mtbr = 0.5 * (r0["tbr70"] + r2["tbr70"])
        mtbr54 = 0.5 * (r0["tbr54"] + r2["tbr54"])
        ok = (mtbr54 <= seed_s1_tbr54 + 0.25) and (mtbr <= seed_s1_tbr70 + 1.0) and (mtir >= seed_s1_tir - 4.0)
        return ok, mtir - 3.0 * mtbr, {"s1_tir": round(mtir, 2), "s1_tbr70": round(mtbr, 2)}

    def _s2_arb(fn: Callable[..., Any], _code: str) -> Tuple[float, Tuple[float, float], Dict[str, Any]]:
        runs = [_simulate_hovorka_dev_episode(*p, arb_fn=fn) for p in dev_profiles]
        m_tir = float(np.mean([r["tir"] for r in runs]))
        m_tbr70 = float(np.mean([r["tbr70"] for r in runs]))
        m_tbr54 = float(np.mean([r["tbr54"] for r in runs]))
        m_tar180 = float(np.mean([r["tar180"] for r in runs]))
        m_gri = float(np.mean([r["gri"] for r in runs]))
        m_bg = float(np.mean([r["mean_bg"] for r in runs]))
        hypo_pen = 15.0 * max(0.0, m_tbr70 - (seed_tbr70 + 0.05)) + 60.0 * m_tbr54
        fitness = m_tir - 2.2 * m_tbr70 - 0.18 * m_gri - hypo_pen
        c0 = float(np.clip(1.0 - m_tbr70 / 10.0, 0.0, 1.0))
        c1 = float(np.clip((m_tir - 65.0) / 30.0, 0.0, 1.0))
        return (
            fitness,
            (c0, c1),
            {
                "dev_tir_pct": round(m_tir, 3),
                "dev_tbr70_pct": round(m_tbr70, 3),
                "dev_tbr54_pct": round(m_tbr54, 3),
                "dev_tar180_pct": round(m_tar180, 3),
                "dev_gri": round(m_gri, 3),
                "dev_mean_bg_mgdl": round(m_bg, 2),
            },
        )

    cascade_b = EvaluationCascade(
        func_name="compute_evolved_aid_arbitration",
        declared_dataset_sources=["synthetic_hovorka_closed_loop_dev"],
        stage0_formal_fn=_s0_arb,
        stage1_screen_fn=_s1_arb,
        stage2_dev_fn=_s2_arb,
    )
    db_b = MAPElitesIslandDatabase(num_islands=2, grid_bins=(5, 5), seed=20261203)
    llm_mut_b = OllamaEvolveMutator(
        model=active_model,
        temperature=0.50,
        timeout_seconds=180.0,
        strict_medgemma2_only=is_strict_medgemma2,
        instruction_override=(
            "Write ONLY the improved Python lines inside `# EVOLVE-BLOCK` in a single ```python ... ``` block "
            "computing scalar `basal_u`, scalar `corr_u`, and `out = np.array([basal_u, corr_u], dtype=np.float64)`. "
            "When `cgm <= 75` or `vel < -0.5`, attenuate `basal_u` and keep `corr_u = 0.0` to prevent post-meal rebound "
            "hypoglycemia! During rising unannounced meals (`cgm > target_g + 20` and `vel > 0.3`), weight `mpc_b`/`oref_b` higher."
        ),
    )
    ast_mut_b = ClosedLoopArbitrationASTMutator(seed=20261203)
    ens_mut_b = HybridEnsembleMutator(llm_mut_b, ast_mut_b, llm_prob=0.35, seed=20261203)

    runner_b = IINTSEvolveRunner(
        seed_code=SEED_AID_ARBITRATION_CODE,
        task_description="Optimize closed-loop AID arbitration under PEDAP-style Skip-Meal-Bolus + nocturnal PISA stress.",
        cascade=cascade_b,
        database=db_b,
        mutator=ens_mut_b,
        migration_interval=2,
    )
    evolve_b = runner_b.run(generations=3, candidates_per_island=2)
    best_arb_code = evolve_b["best_program"]["code"]
    evolved_arb_fn = compile_sandboxed_function(best_arb_code, "compute_evolved_aid_arbitration")
    (OUT_DIR / "evolved_aid_regime_arbitration.py").write_text(best_arb_code, encoding="utf-8")
    print(
        f"[EXP 3.1 DONE] Hovorka dev: TIR {evolve_b['seed_metrics']['dev_tir_pct']:.2f}% -> "
        f"{evolve_b['best_program']['metrics']['dev_tir_pct']:.2f}% | "
        f"TBR70 {evolve_b['seed_metrics']['dev_tbr70_pct']:.2f}% -> {evolve_b['best_program']['metrics']['dev_tbr70_pct']:.2f}%",
        flush=True,
    )

    print("[EXP 3.2] Zero-shot validation on 18 UVa/Padova T1DMS virtual patients (6 child, 6 adolescent, 6 adult)...", flush=True)
    all_vps_raw = list_uva_padova_patients()
    all_vps = (
        [r for r in all_vps_raw if r.age_group == "child"][:6]
        + [r for r in all_vps_raw if r.age_group == "adolescent"][:6]
        + [r for r in all_vps_raw if r.age_group == "adult"][:6]
    )

    vp_rows: List[Dict[str, Any]] = []
    sample_trace: Dict[str, Any] = {}
    for rec in all_vps:
        vp_name = rec.patient_name
        basal_hr = float(rec.basal_rate_u_per_hr)
        isf = float(rec.quest_cf_mgdl_per_u)
        icr = float(rec.quest_cr_g_per_u)
        bw_est = 30.0 if rec.age_group == "child" else (52.0 if rec.age_group == "adolescent" else 75.0)
        m_bfast = float(np.clip(2.0 * icr, 18.0, 55.0))
        m_uam_lunch = float(np.clip(3.2 * icr, 28.0, 75.0))
        m_dinner = float(np.clip(2.4 * icr, 20.0, 65.0))

        pair_m: Dict[str, Dict[str, float]] = {}
        for mode_tag, custom_fn in [("baseline_v2_unified", None), ("evolved_regime_fusion", evolved_arb_fn)]:
            pat = create_uva_padova_patient(vp_name, isf_mode="quest_cf")
            alg = WhiteBoxAIDPumpAlgorithm(
                {
                    "control_law": "unified",
                    "body_weight_kg": bw_est,
                    "basal_rate_u_per_hr": basal_hr,
                    "isf": isf,
                    "icr": icr,
                    "v2_guard_enabled": True,
                    "v2_online_adaptation": False,
                    "guard_c_pareto_iob_adaptive": True,
                    "custom_arbitration_fn": custom_fn,
                }
            )
            sens = NocturnalPISAAndNoiseSensor(seed=77 + sum(ord(ch) for ch in vp_name) % 89, pisa_start_min=90.0, pisa_end_min=125.0, drop_mgdl=38.0)
            bg_vec, cgm_vec = [], []
            for step in range(288):
                t_min = 5.0 * float(step)
                bg = float(pat.get_current_glucose())
                cgm = float(sens.read(bg, t_min).value)
                true_c = m_bfast if step == 48 else (m_uam_lunch if step == 120 else (m_dinner if step == 204 else 0.0))
                ann_c = m_bfast if step == 48 else (m_dinner if step == 204 else 0.0)
                res = alg.predict_insulin(
                    AlgorithmInput(current_glucose=cgm, time_step=5.0, current_time=t_min, carb_intake=ann_c)
                )
                u_u = float(res["total_insulin_delivered"])
                pat.update(time_step=5.0, delivered_insulin=u_u, carb_intake=true_c, current_time=t_min)
                bg_vec.append(bg)
                cgm_vec.append(cgm)

            arr_bg = np.asarray(bg_vec, dtype=np.float64)
            gm = compute_consensus_glycemic_metrics(arr_bg)
            pair_m[mode_tag] = {
                "tir": float(gm["tir_70_180_pct"]),
                "titr": float(100.0 * np.mean((arr_bg >= 70.0) & (arr_bg <= 140.0))),
                "tbr70": float(gm["tbr_lt70_pct"]),
                "tbr54": float(gm["tbr_lt54_pct"]),
                "tar180": float(gm["tar_gt180_pct"]),
                "gri": _compute_gri(arr_bg),
                "mean_bg": float(gm["mean_glucose_mgdl"]),
            }
            if vp_name == "adult#001":
                sample_trace[mode_tag] = {"time_h": [5.0 * s / 60.0 for s in range(288)], "true_bg": bg_vec, "cgm": cgm_vec}

        b, e = pair_m["baseline_v2_unified"], pair_m["evolved_regime_fusion"]
        vp_rows.append(
            {
                "vp_id": vp_name,
                "age_group": rec.age_group,
                "tir_base": round(b["tir"], 2),
                "tir_evolved": round(e["tir"], 2),
                "tir_delta": round(e["tir"] - b["tir"], 2),
                "tbr70_base": round(b["tbr70"], 2),
                "tbr70_evolved": round(e["tbr70"], 2),
                "tbr54_base": round(b["tbr54"], 2),
                "tbr54_evolved": round(e["tbr54"], 2),
                "gri_base": round(b["gri"], 2),
                "gri_evolved": round(e["gri"], 2),
            }
        )

    df_vp = pd.DataFrame(vp_rows)
    df_vp.to_csv(OUT_DIR / "uva_padova_18vp_skip_bolus_pisa_stress.csv", index=False)

    by_age = {
        str(ag): {
            "tir_base": round(float(g["tir_base"].mean()), 2),
            "tir_evolved": round(float(g["tir_evolved"].mean()), 2),
            "tbr70_base": round(float(g["tbr70_base"].mean()), 2),
            "tbr70_evolved": round(float(g["tbr70_evolved"].mean()), 2),
            "gri_base": round(float(g["gri_base"].mean()), 2),
            "gri_evolved": round(float(g["gri_evolved"].mean()), 2),
        }
        for ag, g in df_vp.groupby("age_group", sort=True)
    }
    return {
        "evolve_dev_summary": evolve_b,
        "paired_18vp_tir": _paired_stats(df_vp["tir_base"].tolist(), df_vp["tir_evolved"].tolist()),
        "paired_18vp_tbr70": _paired_stats(df_vp["tbr70_base"].tolist(), df_vp["tbr70_evolved"].tolist()),
        "paired_18vp_gri": _paired_stats(df_vp["gri_base"].tolist(), df_vp["gri_evolved"].tolist()),
        "max_tbr54_evolved": round(float(df_vp["tbr54_evolved"].max()), 3),
        "by_age_group": by_age,
        "sample_trace_adult001": sample_trace,
        "best_arbitration_code": best_arb_code,
    }


def render_fig22_multimodal(exp1: Dict[str, Any], exp2: Dict[str, Any], exp3: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2, "axes.labelsize": 9.2})
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.4), dpi=180)

    # Panel A: D1NAMO Blind Meal-Photo Vision vs Dietitian Ground-Truth Calories
    ax = axes[0, 0]
    recs = exp1["records"]
    gt = [r["ground_truth_kcal"] for r in recs]
    pr = [r["predicted_kcal"] for r in recs]
    ax.scatter(gt, pr, s=68, color="#0f766e", edgecolor="white", zorder=3)
    lim = max(max(gt, default=1000), max(pr, default=1000)) * 1.12
    ax.plot([0, lim], [0, lim], linestyle="--", color="#64748b", linewidth=1.2, label="1:1 Identity")
    for r in recs:
        ax.annotate(r["picture"].replace(".jpg", ""), (r["ground_truth_kcal"], r["predicted_kcal"]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Dietitian Ground-Truth Plate Energy (kcal)")
    ax.set_ylabel("Blind Multimodal Vision Estimate (kcal)")
    ax.set_title(f"A. D1NAMO Real T1D Meal Photos (r={exp1['pearson_r_kcal']:.2f}, MAE={exp1['mae_kcal']:.0f} kcal)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, fontsize=8.0)

    # Panel B: NEJM 2023 PEDAP Blind Device-Issue Triage Breakdown
    ax = axes[0, 1]
    df_t = pd.DataFrame(exp2["records"])
    grp_t = df_t.groupby("gt_inv_device")["subsystem_match"].agg(["count", "mean"]).reset_index()
    bx = np.arange(len(grp_t))
    vals = (100.0 * grp_t["mean"]).to_numpy()
    bars = ax.bar(bx, vals, width=0.52, color="#2563eb")
    for b_i, (bar, cnt) in enumerate(zip(bars, grp_t["count"])):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{vals[b_i]:.0f}% (n={int(cnt)})", ha="center", fontsize=8.2, fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels(grp_t["gt_inv_device"].tolist())
    ax.set_ylim(0, 115)
    ax.set_ylabel("Blind Triage Subsystem Match (%)")
    ax.set_title(f"B. NEJM 2023 PEDAP Clinical Device Triage ({exp2['subsystem_alignment_accuracy_pct']:.1f}% Match)")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 18-VP UVa/Padova Zero-Shot Closed-Loop TIR & GRI Comparison
    ax = axes[1, 0]
    strata = ["child", "adolescent", "adult"]
    sx = np.arange(3)
    w = 0.36
    tb = [exp3["by_age_group"][s]["tir_base"] for s in strata]
    te = [exp3["by_age_group"][s]["tir_evolved"] for s in strata]
    ax.bar(sx - w / 2, tb, width=w, color="#64748b", label="Baseline White-Box Unified + v2")
    ax.bar(sx + w / 2, te, width=w, color="#16a34a", label="AlphaEvolve Regime-Fusion + v2")
    for i, (a, b) in enumerate(zip(tb, te)):
        ax.text(i + w / 2, b + 0.6, f"{b - a:+.2f}%", ha="center", fontsize=8.2, fontweight="bold", color="#15803d")
    ax.set_xticks(sx)
    ax.set_xticklabels(["Children (N=6)", "Adolescents (N=6)", "Adults (N=6)"])
    ax.set_ylim(50, 98)
    ax.set_ylabel("Time-in-Range 70-180 mg/dL (%)")
    ax.set_title("C. Zero-Shot UVa/Padova 18-VP Skip-Bolus + Nocturnal PISA Stress")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True, fontsize=8.0, loc="lower right")

    # Panel D: Representative Trajectory on UVa/Padova adult#001
    ax = axes[1, 1]
    tr_b = exp3["sample_trace_adult001"]["baseline_v2_unified"]
    tr_e = exp3["sample_trace_adult001"]["evolved_regime_fusion"]
    th = tr_b["time_h"]
    ax.axhspan(70, 180, color="#dcfce7", alpha=0.45, label="Target Range (70-180 mg/dL)")
    ax.axvspan(1.5, 2.08, color="#fee2e2", alpha=0.55, label="Nocturnal PISA (-38 mg/dL)")
    ax.axvline(10.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Skip-Bolus Lunch (0g Announced)")
    ax.plot(th, tr_b["true_bg"], color="#475569", linewidth=1.8, linestyle="--", label="True BG: Baseline Unified")
    ax.plot(th, tr_e["true_bg"], color="#0f766e", linewidth=2.2, label="True BG: AlphaEvolve Regime-Fusion")
    ax.set_xlabel("Simulation Time (hours)")
    ax.set_ylabel("Blood Glucose (mg/dL)")
    ax.set_title("D. UVa/Padova adult#001: Nocturnal PISA + Unannounced Lunch")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, fontsize=7.6, ncol=2, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client, active_model, installed_models, is_medgemma2 = _resolve_best_local_vision_or_med_client()
    print(f"[MODEL CHECK] Installed={installed_models} | Active={active_model} (medgemma2_complete={is_medgemma2})", flush=True)

    exp1 = run_exp1_d1namo_meal_photos(client)
    exp2 = run_exp2_pedap_clinical_device_triage(client)
    exp3 = run_exp3_closed_loop_evolve_and_uva_padova(active_model, is_medgemma2)

    render_fig22_multimodal(exp1, exp2, exp3, FIG_PATH)

    summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "clinical_use": False,
        "medical_device": False,
        "installed_ollama_models": installed_models,
        "active_model_used": active_model,
        "medgemma2_blob_status": (
            "complete"
            if is_medgemma2
            else "partial_991mb_on_d_drive_ipv6_timeout_fallback_used_for_benchmark_only"
        ),
        "exp1_d1namo_blind_meal_photo_vision": exp1,
        "exp2_pedap_blind_clinical_device_triage": exp2,
        "exp3_closed_loop_evolve_uva_padova_18vp": {k: v for k, v in exp3.items() if k != "sample_trace_adult001"},
    }
    raw = json.dumps(summary, indent=2).encode("utf-8")
    (OUT_DIR / "experiment_summary.json").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    (OUT_DIR / "experiment_summary.json.sha256").write_text(f"{sha}  experiment_summary.json\n", encoding="utf-8")
    print(f"[ALL DONE] Completed in {summary['elapsed_seconds']}s | SHA-256={sha}", flush=True)


if __name__ == "__main__":
    main()
