"""Formal & Differential Verification Suite for Symbolic 11p/61p, A_niveau_CGM, and Lean 4 SDK Proofs."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

import iints
from iints.analysis.glycemic_math import project_ar2_schur_stable, trapezoidal_time_in_bands
from iints.core.supervisor import IndependentSupervisor
from iints.forecasting.models.symbolic_microdynamics import (
    C99_CTX_GUARD_BAND_Q8,
    C99_CTX_MAX_BASAL_Q18,
    C99_CTX_SCALE_INS_Q18,
    C99_Q8_SCALE,
    CAUSAL_MONO_B133_Q8,
    CAUSAL_MONO_W133_Q14,
    ANiveauCGM25Predictor,
    PhysioSafePredictiveShieldQ18,
    PredictiveSafetyShieldQ18,
    Symbolic11pPredictor,
    SymbolicContext133pPredictor,
    SymbolicSparse61pPredictor,
    basal_u_to_q18,
    bolus_u_to_q18,
    c99_physio_safe_shield_step,
    c99_predictive_safety_shield_step,
    carbs_g_to_q14,
    extract_causal_a_niveau_features25,
    extract_causal_a_niveau_timeline25,
    glucose_mgdl_to_q8,
    symbolic_context_reset_fp,
    symbolic_context_reset_fp64,
    symbolic_context_reset_rat,
    symbolic_context_update_fp,
    symbolic_context_update_fp64,
    symbolic_context_update_rat,
    symbolic_forecast_11p_fp64,
    symbolic_forecast_11p_q8,
    symbolic_forecast_11p_rat,
    symbolic_forecast_61p_fp64,
    symbolic_forecast_61p_q8,
    symbolic_forecast_61p_rat,
    symbolic_forecast_133p_fp64,
    symbolic_forecast_133p_q8,
    symbolic_forecast_133p_rat,
    symbolic_reset_fp64,
    symbolic_reset_q8,
    symbolic_reset_rat,
    symbolic_stream_series,
    symbolic_update_fp64,
    symbolic_update_q8,
    symbolic_update_rat,
)
from iints.research.statistics import classify_mece_equivalence_outcome
from iints.sdk2.contracts import AlgorithmSpec, EvaluationSpec, MissingDataContract
from iints.sdk2.forecasters import create_forecaster, evaluate_forecasters_on_trace, list_forecasters

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_PKG_DIR = REPO_ROOT / "formal" / "lean_sdk_proofs"


def _lean_verifier_binary() -> Path:
    candidates = [
        LEAN_PKG_DIR / ".lake" / "build" / "bin" / "iints_sdk_lean_verifier.exe",
        LEAN_PKG_DIR / ".lake" / "build" / "bin" / "iints_sdk_lean_verifier",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    lake_cmd = shutil.which("lake")
    if lake_cmd is None:
        elan_bin = Path.home() / ".elan" / "bin"
        for name in ("lake.exe", "lake"):
            cand_lake = elan_bin / name
            if cand_lake.exists():
                lake_cmd = str(cand_lake)
                break
    if lake_cmd is not None:
        subprocess.run([lake_cmd, "build"], cwd=str(LEAN_PKG_DIR), check=True, timeout=300)
        for cand in candidates:
            if cand.exists():
                return cand
    pytest.skip("Lean 4 toolchain (elan/lake) not installed on this runner; static 118-theorem source audit active.")


def _query_lean_verifier(commands: List[str]) -> List[Dict[str, object]]:
    exe = _lean_verifier_binary()
    payload = "\n".join(commands) + "\n"
    proc = subprocess.run(
        [str(exe)],
        input=payload,
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == len(commands), f"Expected {len(commands)} responses, got {len(lines)}: {proc.stdout}"
    parsed = [json.loads(ln) for ln in lines]
    for item in parsed:
        assert "error" not in item, f"Lean verifier returned error: {item}"
    return parsed


def test_lean4_verifier_binary_and_zero_sorries_zero_custom_axioms() -> None:
    """Verify 118 audited Lean 4 theorems, 0 sorries, and 0 custom axioms via static & binary checks."""
    # 1. Always run independent static scan across all .lean source files on every OS/CI runner
    lean_files = sorted(LEAN_PKG_DIR.rglob("*.lean"))
    assert len(lean_files) >= 7
    for lf in lean_files:
        if ".lake" in lf.parts:
            continue
        text = lf.read_text(encoding="utf-8")
        no_block = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
        no_comments = re.sub(r"--[^\n]*", "", no_block)
        assert not re.search(r"\bsorry\b", no_comments), f"Found forbidden `sorry` in {lf}"
        assert not re.search(r"^\s*axiom\b", no_comments, flags=re.MULTILINE), f"Found custom `axiom` in {lf}"

    audit_src = (LEAN_PKG_DIR / "IintsSdkProofs" / "AuditAxioms.lean").read_text(encoding="utf-8")
    list_block = audit_src.split("auditedSdkTheorems", 1)[1].split("auditedSdkTheoremCount", 1)[0]
    audited_names = re.findall(r"``([A-Za-z0-9_']+)", list_block)
    assert len(audited_names) == 118
    assert len(set(audited_names)) == 118

    # 2. Query compiled Lean 4 differential verifier binary whenever elan/lake or binary is available
    info = _query_lean_verifier(["info"])[0]
    assert info["package"] == "iints_sdk_proofs"
    assert int(info["audited_theorems"]) == 118
    assert int(info["custom_axioms"]) == 0
    assert int(info["sorries"]) == 0
    assert info["clinical_use"] is False
    assert info["medical_device"] is False


def test_symbolic_11p_and_61p_exact_rational_and_q8_parity_against_lean4_kernel() -> None:
    """Prove 0-LSB Q8 parity and exact Fraction parity between Python and Lean 4 across multi-segment traces."""
    # Trajectory covering euglycemia, steep meal climb, saturation >390, sharp drop <90 (hinge active), and reset
    segment_steps = [
        (True, 118.5),
        (False, 124.25),
        (False, 139.75),
        (False, 168.0),
        (False, 215.5),
        (False, 388.0),
        (False, 398.5),
        (True, 102.0),   # simulated post-gap reset
        (False, 88.25),  # activates max(90 - G, 0) low-glucose hinge
        (False, 76.5),
        (False, 64.0),
        (False, 42.5),
    ]

    q8_cmds: List[str] = []
    rat_cmds: List[str] = []

    py_q8_11_outs: List[tuple[tuple[int, int, int], tuple[int, ...]]] = []
    py_q8_61_outs: List[tuple[tuple[int, int, int], tuple[int, ...]]] = []
    py_rat_11_outs: List[tuple[tuple[Fraction, Fraction, Fraction], tuple[Fraction, ...]]] = []
    py_rat_61_outs: List[tuple[tuple[Fraction, Fraction, Fraction], tuple[Fraction, ...]]] = []

    st_q8 = symbolic_reset_q8(glucose_mgdl_to_q8(120.0))
    st_rat = symbolic_reset_rat(Fraction(120, 1))
    st_fp = symbolic_reset_fp64(120.0)

    max_diff_11_q8_vs_fp = 0.0
    max_diff_61_q8_vs_fp = 0.0

    for is_reset, g_val in segment_steps:
        gq = glucose_mgdl_to_q8(g_val)
        grat = Fraction(int(round(g_val * 4)), 4)
        rst_flag = "1" if is_reset else "0"

        q8_cmds.append(f"sym_q8_step 11 {rst_flag} {st_q8.last} {st_q8.filter} {st_q8.velocity} {gq}")
        q8_cmds.append(f"sym_q8_step 61 {rst_flag} {st_q8.last} {st_q8.filter} {st_q8.velocity} {gq}")
        rat_cmds.append(
            f"sym_rat_step 11 {rst_flag} "
            f"{st_rat.last.numerator} {st_rat.last.denominator} "
            f"{st_rat.filter.numerator} {st_rat.filter.denominator} "
            f"{st_rat.velocity.numerator} {st_rat.velocity.denominator} "
            f"{grat.numerator} {grat.denominator}"
        )
        rat_cmds.append(
            f"sym_rat_step 61 {rst_flag} "
            f"{st_rat.last.numerator} {st_rat.last.denominator} "
            f"{st_rat.filter.numerator} {st_rat.filter.denominator} "
            f"{st_rat.velocity.numerator} {st_rat.velocity.denominator} "
            f"{grat.numerator} {grat.denominator}"
        )

        st_q8 = symbolic_reset_q8(gq) if is_reset else symbolic_update_q8(st_q8, gq)
        st_rat = symbolic_reset_rat(grat) if is_reset else symbolic_update_rat(st_rat, grat)
        st_fp = symbolic_reset_fp64(g_val) if is_reset else symbolic_update_fp64(st_fp, g_val)

        out11_q8 = symbolic_forecast_11p_q8(st_q8)
        out61_q8 = symbolic_forecast_61p_q8(st_q8)
        out11_rat = symbolic_forecast_11p_rat(st_rat)
        out61_rat = symbolic_forecast_61p_rat(st_rat)
        out11_fp = symbolic_forecast_11p_fp64(st_fp)
        out61_fp = symbolic_forecast_61p_fp64(st_fp)

        py_q8_11_outs.append(((st_q8.last, st_q8.filter, st_q8.velocity), out11_q8))
        py_q8_61_outs.append(((st_q8.last, st_q8.filter, st_q8.velocity), out61_q8))
        py_rat_11_outs.append(((st_rat.last, st_rat.filter, st_rat.velocity), out11_rat))
        py_rat_61_outs.append(((st_rat.last, st_rat.filter, st_rat.velocity), out61_rat))

        # Check float64 vs exact rational (< 1e-12 mg/dL) and Q8 vs float64 formal bounds
        np.testing.assert_allclose(out11_fp, [float(q) for q in out11_rat], atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(out61_fp, [float(q) for q in out61_rat], atol=1e-12, rtol=0.0)

        diff_11 = float(np.max(np.abs(np.array(out11_q8, dtype=float) / 256.0 - out11_fp)))
        diff_61 = float(np.max(np.abs(np.array(out61_q8, dtype=float) / 256.0 - out61_fp)))
        max_diff_11_q8_vs_fp = max(max_diff_11_q8_vs_fp, diff_11)
        max_diff_61_q8_vs_fp = max(max_diff_61_q8_vs_fp, diff_61)

    assert max_diff_11_q8_vs_fp < 0.1068, f"11p Q8 discrepancy exceeded formal bound: {max_diff_11_q8_vs_fp}"
    assert max_diff_61_q8_vs_fp < 0.1354, f"61p Q8 discrepancy exceeded formal bound: {max_diff_61_q8_vs_fp}"

    lean_q8_res = _query_lean_verifier(q8_cmds)
    lean_rat_res = _query_lean_verifier(rat_cmds)

    for idx in range(len(segment_steps)):
        r11_q8 = lean_q8_res[2 * idx]
        r61_q8 = lean_q8_res[2 * idx + 1]
        assert tuple(r11_q8["state"]) == py_q8_11_outs[idx][0]  # type: ignore[arg-type]
        assert tuple(r11_q8["out"]) == py_q8_11_outs[idx][1]    # type: ignore[arg-type]
        assert tuple(r61_q8["state"]) == py_q8_61_outs[idx][0]  # type: ignore[arg-type]
        assert tuple(r61_q8["out"]) == py_q8_61_outs[idx][1]    # type: ignore[arg-type]

        r11_rat = lean_rat_res[2 * idx]
        r61_rat = lean_rat_res[2 * idx + 1]
        lean_st_11 = tuple(
            Fraction(int(n), int(d))
            for n, d in zip(r11_rat["state_num"], r11_rat["state_den"])  # type: ignore[arg-type]
        )
        lean_out_11 = tuple(
            Fraction(int(n), int(d))
            for n, d in zip(r11_rat["out_num"], r11_rat["out_den"])  # type: ignore[arg-type]
        )
        lean_out_61 = tuple(
            Fraction(int(n), int(d))
            for n, d in zip(r61_rat["out_num"], r61_rat["out_den"])  # type: ignore[arg-type]
        )
        assert lean_st_11 == py_rat_11_outs[idx][0]
        assert lean_out_11 == py_rat_11_outs[idx][1]
        assert lean_out_61 == py_rat_61_outs[idx][1]


def test_lean4_differential_parity_trapezoidal_tir_ar2_mece6_and_supervisor() -> None:
    """Cross-verify Python glycemic math, AR(2) Schur projection, MECE-6 stats, and Supervisor against Lean 4."""
    # 1. Trapezoidal Time-in-Bands across flat, multi-threshold rising, and multi-threshold falling segments
    seg_pairs = [(48, 48), (70, 180), (255, 255), (40, 300), (280, 45), (62, 195), (210, 68)]
    trap_cmds = [f"trap_bands {g0} 1 {g1} 1" for g0, g1 in seg_pairs]
    trap_res = _query_lean_verifier(trap_cmds)
    keys = ("vlow_lt_54_pct", "low_54_70_pct", "tir_70_180_pct", "high_180_250_pct", "vhigh_gt_250_pct")
    for (g0, g1), lres in zip(seg_pairs, trap_res):
        assert lres["sum_exact_one"] is True
        lean_pcts = [
            100.0 * float(Fraction(int(n), int(d)))
            for n, d in zip(lres["num"], lres["den"])  # type: ignore[arg-type]
        ]
        py_bands = trapezoidal_time_in_bands([0.0, 5.0], [float(g0), float(g1)])
        py_pcts = [py_bands[k] for k in keys]
        np.testing.assert_allclose(py_pcts, lean_pcts, atol=1e-11, rtol=0.0)
        assert abs(sum(py_pcts) - 100.0) < 1e-11

    # 2. Jury-Schur AR(2) stability projection on both stable and explosive raw inputs
    ar2_cases = [(-0.04, 0.45), (0.35, 1.40), (-3.50, -1.25), (0.0, -0.9995), (-0.80, 0.85)]
    ar2_cmds = [
        f"ar2_proj {int(round(r * 10000))} 10000 {int(round(m * 10000))} 10000 1 1000"
        for r, m in ar2_cases
    ]
    ar2_res = _query_lean_verifier(ar2_cmds)
    for (r_in, m_in), lres in zip(ar2_cases, ar2_res):
        assert lres["schur_ok"] is True
        py_r, py_m = project_ar2_schur_stable(r_in, m_in, margin=1e-3)
        lean_r = float(Fraction(int(lres["r_num"]), int(lres["r_den"])))  # type: ignore[arg-type]
        lean_m = float(Fraction(int(lres["m_num"]), int(lres["m_den"])))  # type: ignore[arg-type]
        assert abs(py_r - lean_r) < 1e-12
        assert abs(py_m - lean_m) < 1e-12

    # 3. 6-Category MECE classifier (`A1, A2, B1, B2, C1, C2`)
    mece_cases = [
        (-0.85, -1.20, -0.50, 0.50, "A1"),
        (-0.25, -0.45, -0.05, 0.50, "A2"),
        (0.04, -0.30, 0.35, 0.50, "B1"),
        (-0.15, -0.80, 0.25, 0.50, "B2"),
        (0.30, 0.05, 0.48, 0.50, "C1"),
        (0.75, 0.40, 1.10, 0.50, "C2"),
    ]
    mece_cmds = [
        f"mece6 {int(round(d * 100))} 100 {int(round(lo * 100))} 100 "
        f"{int(round(hi * 100))} 100 {int(round(delta * 100))} 100"
        for d, lo, hi, delta, _ in mece_cases
    ]
    mece_res = _query_lean_verifier(mece_cmds)
    for (d, lo, hi, delta, expected), lres in zip(mece_cases, mece_res):
        py_cat = classify_mece_equivalence_outcome(d, lo, hi, margin_delta=delta)["category"]
        assert py_cat == expected
        assert lres["category"] == expected

    # 4. IndependentSupervisor hard safety shutoff & IOB/bolus capping parity
    sup_cases = [
        # (proposed_u, current_g, pred30, iob, expected_lean_hard_cap, expected_py_tapered)
        (4.0, 165.0, 160.0, 2.0, 4.0, 4.0),   # normal safe delivery above 160 mg/dL (exact match)
        (4.0, 145.0, 140.0, 0.4, 4.0, 4.0),   # normal safe delivery with IOB <= 0.5 U (exact match)
        (4.0, 145.0, 140.0, 2.0, 4.0, 4.0 * (1.0 - float(np.exp(-45.0 / 50.0)))),  # heuristic IOB taper <= Lean envelope
        (22.0, 180.0, 175.0, 2.0, 15.0, 15.0),  # capped by max_insulin_per_bolus = 15 U
        (8.0, 165.0, 160.0, 17.5, 2.5, 2.5),    # capped by max_iob headroom = 20 - 17.5 = 2.5 U
        (6.0, 68.0, 95.0, 1.0, 0.0, 0.0),       # shutoff by hypo_cutoff = 70 mg/dL
        (6.0, 110.0, 58.0, 1.0, 0.0, 0.0),      # shutoff by predicted_hypoglycemia_threshold = 60 mg/dL
    ]
    sup_cmds = [
        f"supervisor {int(round(u * 10))} 10 {int(round(g * 10))} 10 "
        f"{int(round(p30 * 10))} 10 0 1 {int(round(iob * 10))} 10"
        for u, g, p30, iob, _, _ in sup_cases
    ]
    sup_res = _query_lean_verifier(sup_cmds)
    for (u, g, p30, iob, expected_lean_u, expected_py_u), lres in zip(sup_cases, sup_res):
        sup = IndependentSupervisor(contract_enabled=False)
        out = sup.evaluate_safety(
            current_glucose=g,
            proposed_insulin=u,
            current_time=0.0,
            current_iob=iob,
            predicted_glucose_30min=p30,
        )
        lean_u = float(Fraction(int(lres["approved_num"]), int(lres["approved_den"])))  # type: ignore[arg-type]
        py_u = float(out["approved_insulin"])
        assert abs(lean_u - expected_lean_u) < 1e-9
        assert abs(py_u - expected_py_u) < 1e-9
        assert 0.0 <= py_u <= lean_u + 1e-12


def test_a_niveau_cgm_25f_and_symbolic_window_forecasters_conformal_and_checkpoints() -> None:
    """Verify WindowForecaster contracts, segment-respecting 25-feature extraction, conformal PIs, and serialization."""
    assert hasattr(iints, "Symbolic11pPredictor")
    assert hasattr(iints, "SymbolicSparse61pPredictor")
    assert hasattr(iints, "ANiveauCGM25Predictor")

    rng = np.random.default_rng(42)
    t_grid = np.arange(0, 320, dtype=float) * 5.0
    g_clean = 125.0 + 38.0 * np.sin(t_grid / 95.0) + 14.0 * np.cos(t_grid / 40.0) + rng.normal(0.0, 1.8, size=len(t_grid))
    g_with_gap = g_clean.copy()
    g_with_gap[150:154] = np.nan  # 20-min sensor gap

    # Segment-aware timeline extractor must never emit valid full-25 windows until 25 contiguous samples post-gap
    feats_tl, valid_tl = extract_causal_a_niveau_timeline25(g_with_gap, time_minutes=t_grid, require_full_25=True)
    assert feats_tl.shape == (len(t_grid), 25)
    assert not np.any(valid_tl[150 : 154 + 24])
    assert bool(valid_tl[154 + 24]) is True

    # Construct supervised 25-step windows -> +30 min (6-step) targets on contiguous pre-gap & post-gap segments
    xs, ys = [], []
    for end_i in range(25, len(g_clean) - 6):
        xs.append(g_clean[end_i - 25 : end_i])
        ys.append(g_clean[end_i + 5])
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    assert extract_causal_a_niveau_features25(x_arr[:8]).shape == (8, 25)

    n_tr = 160
    # Purge 31 steps (25 lookback + 6 target) between train and conformal calibration
    x_tr, y_tr = x_arr[:n_tr], y_arr[:n_tr]
    x_cal, y_cal = x_arr[n_tr + 31 : n_tr + 85], y_arr[n_tr + 31 : n_tr + 85]
    x_te, y_te = x_arr[n_tr + 95 :], y_arr[n_tr + 95 :]

    models = [
        Symbolic11pPredictor(target_horizon_minutes=30, fixed_point_q8=False),
        Symbolic11pPredictor(target_horizon_minutes=30, fixed_point_q8=True),
        SymbolicSparse61pPredictor(target_horizon_minutes=30, fixed_point_q8=False),
        SymbolicSparse61pPredictor(target_horizon_minutes=30, fixed_point_q8=True),
        ANiveauCGM25Predictor(alpha=200.0, target_horizon_minutes=30),
    ]
    for model in models:
        model.fit(x_tr, y_tr, x_cal, y_cal)
        pt, lo, hi = model.predict_intervals(x_te)
        assert pt.shape == y_te.shape
        assert lo is not None and hi is not None
        assert np.all(lo <= pt) and np.all(pt <= hi)
        assert np.all((pt >= 40.0) & (pt <= 400.0))

        ckpt = model.to_checkpoint_dict()
        assert ckpt["clinical_use"] is False
        assert ckpt["medical_device"] is False
        restored = model.__class__.from_checkpoint_dict(ckpt)
        pt2, lo2, hi2 = restored.predict_intervals(x_te)
        np.testing.assert_allclose(pt, pt2, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(lo, lo2, atol=1e-12, rtol=0.0)  # type: ignore[arg-type]
        np.testing.assert_allclose(hi, hi2, atol=1e-12, rtol=0.0)  # type: ignore[arg-type]

        recs = restored.predict_records(x_te[:3], ["2026-01-01T00:00:00Z"] * 3, horizon_minutes=30)
        assert len(recs) == 3
        assert all(r.clinical_use is False for r in recs)

    # Multimodal 3-D [N, L, 4] verification for SymbolicContext133pPredictor (`FP64` and `Q8/Q18/Q14`)
    bas_3d = np.full_like(x_arr, 0.075)
    bol_3d = np.zeros_like(x_arr)
    bol_3d[:, -4] = 4.25
    crb_3d = np.zeros_like(x_arr)
    crb_3d[:, -4] = 45.0
    x_ctx = np.stack([x_arr, bas_3d, bol_3d, crb_3d], axis=2)

    for fp_flag in (False, True):
        ctx_model = SymbolicContext133pPredictor(target_horizon_minutes=30, fixed_point_fp=fp_flag)
        ctx_model.fit(x_ctx[:n_tr], y_tr, x_ctx[n_tr + 31 : n_tr + 85], y_cal)
        pt_c, lo_c, hi_c = ctx_model.predict_intervals(x_ctx[n_tr + 95 :])
        assert pt_c.shape == y_te.shape
        assert lo_c is not None and hi_c is not None
        assert np.all(lo_c <= pt_c) and np.all(pt_c <= hi_c)
        assert np.all((pt_c >= 40.0) & (pt_c <= 400.0))
        ckpt_c = ctx_model.to_checkpoint_dict()
        rest_c = SymbolicContext133pPredictor.from_checkpoint_dict(ckpt_c)
        np.testing.assert_allclose(pt_c, rest_c.predict(x_ctx[n_tr + 95 :]), atol=1e-12, rtol=0.0)


def test_symbolic_context_133p_and_predictive_safety_shield_q18_parity_against_lean4_kernel() -> None:
    """Prove 0-LSB Q8/Q18/Q14 & exact Fraction parity for 9-state Symbolic_context 133p + 29-LSB Safety Shield."""
    assert hasattr(iints, "SymbolicContext133pPredictor")
    assert hasattr(iints, "PredictiveSafetyShieldQ18")

    # (is_reset, glucose_mgdl, basal_5m_u, bolus_5m_u, carbs_5m_g)
    ctx_steps = [
        (True, 122.0, 0.075, 0.0, 0.0),
        (False, 125.5, 0.080, 6.25, 65.0),
        (False, 138.25, 0.110, 0.0, 0.0),
        (False, 164.0, 0.145, 0.0, 0.0),
        (False, 189.75, 0.160, 1.50, 0.0),
        (True, 108.0, 0.050, 0.0, 0.0),   # post-gap segment reset
        (False, 91.5, 0.025, 0.0, 0.0),
        (False, 82.25, 0.0, 0.0, 15.0),   # low-glucose hinge + rescue carbs
        (False, 74.0, 0.0, 0.0, 0.0),
    ]

    fp_cmds: List[str] = []
    rat_cmds: List[str] = []
    py_fp_expected: List[tuple[tuple[int, ...], tuple[int, ...]]] = []
    py_rat_expected: List[tuple[tuple[Fraction, ...], tuple[Fraction, ...]]] = []

    st_fp = symbolic_context_reset_fp(glucose_mgdl_to_q8(120.0), 0, 0, 0)
    st_rat = symbolic_context_reset_rat(Fraction(120, 1))
    st_f64 = symbolic_context_reset_fp64(120.0)
    max_ctx_q_err = 0.0

    for is_rst, g_v, bas_v, bol_v, crb_v in ctx_steps:
        gq = glucose_mgdl_to_q8(g_v)
        basq = basal_u_to_q18(bas_v)
        bolq = bolus_u_to_q18(bol_v)
        crbq = carbs_g_to_q14(crb_v)

        grat = Fraction(int(round(g_v * 4)), 4)
        bas_rat = Fraction(int(round(bas_v * 1000)), 1000)
        bol_rat = Fraction(int(round(bol_v * 100)), 100)
        crb_rat = Fraction(int(round(crb_v * 10)), 10)
        rf = "1" if is_rst else "0"

        fp_cmds.append(
            f"sym_ctx_fp_step {rf} "
            f"{st_fp.cgm.last} {st_fp.cgm.filter} {st_fp.cgm.velocity} "
            f"{st_fp.fast_basal_q18} {st_fp.fast_bolus_q18} {st_fp.fast_carbs_q14} "
            f"{st_fp.slow_basal_q18} {st_fp.slow_bolus_q18} {st_fp.slow_carbs_q14} "
            f"{gq} {basq} {bolq} {crbq}"
        )
        prev_rats = (
            st_rat.cgm.last,
            st_rat.cgm.filter,
            st_rat.cgm.velocity,
            st_rat.fast_basal,
            st_rat.fast_bolus,
            st_rat.fast_carbs,
            st_rat.slow_basal,
            st_rat.slow_bolus,
            st_rat.slow_carbs,
            grat,
            bas_rat,
            bol_rat,
            crb_rat,
        )
        rat_cmds.append(
            f"sym_ctx_rat_step {rf} " + " ".join(f"{q.numerator} {q.denominator}" for q in prev_rats)
        )

        st_fp = (
            symbolic_context_reset_fp(gq, basq, bolq, crbq)
            if is_rst
            else symbolic_context_update_fp(st_fp, gq, basq, bolq, crbq)
        )
        st_rat = (
            symbolic_context_reset_rat(grat, bas_rat, bol_rat, crb_rat)
            if is_rst
            else symbolic_context_update_rat(st_rat, grat, bas_rat, bol_rat, crb_rat)
        )
        st_f64 = (
            symbolic_context_reset_fp64(g_v, bas_v, bol_v, crb_v)
            if is_rst
            else symbolic_context_update_fp64(st_f64, g_v, bas_v, bol_v, crb_v)
        )

        out_fp = symbolic_forecast_133p_q8(st_fp)
        out_rat = symbolic_forecast_133p_rat(st_rat)
        out_f64 = symbolic_forecast_133p_fp64(st_f64)

        np.testing.assert_allclose(out_f64, [float(q) for q in out_rat], atol=1e-11, rtol=0.0)
        q_err = float(np.max(np.abs(np.array(out_fp, dtype=float) / 256.0 - out_f64)))
        max_ctx_q_err = max(max_ctx_q_err, q_err)

        py_fp_expected.append(
            (
                (
                    st_fp.cgm.last,
                    st_fp.cgm.filter,
                    st_fp.cgm.velocity,
                    st_fp.fast_basal_q18,
                    st_fp.fast_bolus_q18,
                    st_fp.fast_carbs_q14,
                    st_fp.slow_basal_q18,
                    st_fp.slow_bolus_q18,
                    st_fp.slow_carbs_q14,
                ),
                out_fp,
            )
        )
        py_rat_expected.append(
            (
                (
                    st_rat.cgm.last,
                    st_rat.cgm.filter,
                    st_rat.cgm.velocity,
                    st_rat.fast_basal,
                    st_rat.fast_bolus,
                    st_rat.fast_carbs,
                    st_rat.slow_basal,
                    st_rat.slow_bolus,
                    st_rat.slow_carbs,
                ),
                out_rat,
            )
        )

    # Quantization error must lie strictly below the 29-LSB (0.11328125 mg/dL) formal guard-band
    assert max_ctx_q_err < float(C99_CTX_GUARD_BAND_Q8) / 256.0

    lean_fp = _query_lean_verifier(fp_cmds)
    lean_rat = _query_lean_verifier(rat_cmds)
    for idx in range(len(ctx_steps)):
        assert tuple(lean_fp[idx]["state"]) == py_fp_expected[idx][0]  # type: ignore[arg-type]
        assert tuple(lean_fp[idx]["out"]) == py_fp_expected[idx][1]    # type: ignore[arg-type]

        lr_st = tuple(
            Fraction(int(n), int(d))
            for n, d in zip(lean_rat[idx]["state_num"], lean_rat[idx]["state_den"])  # type: ignore[arg-type]
        )
        lr_out = tuple(
            Fraction(int(n), int(d))
            for n, d in zip(lean_rat[idx]["out_num"], lean_rat[idx]["out_den"])  # type: ignore[arg-type]
        )
        assert lr_st == py_rat_expected[idx][0]
        assert lr_out == py_rat_expected[idx][1]

    # Bit-exact differential check of `c99_predictive_safety_shield_step` / `PredictiveSafetyShieldQ18` vs Lean 4
    susp_q8 = 70 * C99_Q8_SCALE  # 17920
    gb_q8 = C99_CTX_GUARD_BAND_Q8  # 29 -> threshold = 17949 (70.11328125 mg/dL)
    u_max_q18 = C99_CTX_MAX_BASAL_Q18  # 2.50 U = 655360
    iob_max_q18 = 5 * C99_CTX_SCALE_INS_Q18  # 5.0 U = 1310720

    safe_fc = [32000 - 400 * k for k in range(12)]          # min = 27600 (107.8 mg/dL, safe)
    guardband_fc = [24000 - 550 * k for k in range(11)] + [17948]  # 70.109 mg/dL <= 70 + 29/256 -> MUST SUSPEND!

    shield_cases = [
        (262144, 131072, safe_fc),           # normal 0.50 U proposal with 1.0 U active IOB
        (262144, 99999999, safe_fc),         # runaway upstream proposal -> capped at u_max_q18
        (1250000, 500000, safe_fc),          # near IOB ceiling -> capped at exact IOB headroom
        (262144, -50000, safe_fc),           # negative proposal -> clamped to 0
        (262144, 200000, guardband_fc),      # inside 29-LSB guard band above 70.0 -> PLGS forces u_cmd = 0!
    ]
    shield_cmds = [
        f"shield_fp_step {iob_q} {u_p} {susp_q8} {gb_q8} {u_max_q18} {iob_max_q18} "
        + " ".join(str(x) for x in fc_vec)
        for iob_q, u_p, fc_vec in shield_cases
    ]
    lean_shield = _query_lean_verifier(shield_cmds)
    for (iob_q, u_p, fc_vec), lsh in zip(shield_cases, lean_shield):
        py_u, py_iob_next = c99_predictive_safety_shield_step(
            iob_q,
            fc_vec,
            u_p,
            suspend_q8=susp_q8,
            guard_band_q8=gb_q8,
            u_max_q18=u_max_q18,
            iob_max_q18=iob_max_q18,
        )
        assert py_u == int(lsh["u_cmd"])        # type: ignore[arg-type]
        assert py_iob_next == int(lsh["iob_next"])  # type: ignore[arg-type]
        assert 0 <= py_u <= u_max_q18
        assert 0 <= py_iob_next <= iob_max_q18
    # Explicitly confirm the 29-LSB guard-band case zeroed delivery
    assert int(lean_shield[-1]["u_cmd"]) == 0  # type: ignore[arg-type]

    # Stateful wrapper snapshot round-trip check
    shield_obj = PredictiveSafetyShieldQ18(suspend_threshold_mgdl=70.0, max_step_insulin_u=2.5, max_iob_u=5.0)
    res_safe = shield_obj.step([120.0] * 12, proposed_insulin_u=0.8)
    assert res_safe["plgs_triggered"] is False and float(res_safe["approved_insulin_u"]) > 0.0
    saved_sh = shield_obj.get_state()
    res_hypo = shield_obj.step([115.0] * 11 + [70.10], proposed_insulin_u=1.5)
    assert res_hypo["plgs_triggered"] is True and int(res_hypo["u_cmd_q18"]) == 0
    shield_obj.set_state(saved_sh)
    assert shield_obj.get_state() == saved_sh


def test_sdk2_blind_causal_zero_lookahead_for_all_coupled_forecasters() -> None:
    """Prove exact zero future-perturbation sensitivity (`max |Delta| == 0.0`) in SDK 2.0 blind evaluation."""
    registered = set(list_forecasters())
    coupled_ids = (
        "symbolic_11p",
        "symbolic_11p_q8",
        "symbolic_sparse_61p",
        "symbolic_sparse_61p_q8",
        "symbolic_context_133p",
        "symbolic_context_133p_fp",
        "a_niveau_cgm_25f",
    )
    assert set(coupled_ids).issubset(registered)

    n = 180
    t_min = np.arange(n, dtype=float) * 5.0
    bg_true = 130.0 + 32.0 * np.sin(t_min / 80.0) + 12.0 * np.cos(t_min / 35.0)
    cgm_disp = bg_true.copy()
    is_drop = np.zeros(n, dtype=bool)
    is_drop[105:108] = True
    cgm_disp[is_drop] = np.nan

    rec_steps = np.full(n, -1, dtype=int)
    for k in range(12):
        if 108 + k < n:
            rec_steps[108 + k] = k

    trace = pd.DataFrame(
        {
            "t_min": t_min,
            "minute_of_day": np.mod(t_min, 1440.0),
            "eval_hour": t_min / 60.0,
            "in_eval_window": np.arange(n) >= 90,
            "bg_true_mgdl": bg_true,
            "cgm_clean_mgdl": bg_true,
            "cgm_displayed_mgdl": cgm_disp,
            "is_dropout": is_drop,
            "is_stale_displayed": is_drop,
            "steps_since_recovery": rec_steps,
            "basal_u": np.full(n, 0.075),
            "bolus_u": np.zeros(n),
            "insulin_u": np.full(n, 0.075),
            "carbs_announced_g": np.zeros(n),
        }
    )

    specs = [AlgorithmSpec(model_id=mid) for mid in coupled_ids]
    eval_spec = EvaluationSpec(
        prediction_horizon_minutes=30,
        extra_horizons_minutes=[15, 60],
        missing_data_contract=MissingDataContract(
            impute_before_algorithm="none",
            allow_last_valid_observation=True,
        ),
    )

    df_base = evaluate_forecasters_on_trace(trace, specs, eval_spec, step_minutes=5.0)
    assert not df_base.empty
    assert set(df_base["algorithm_id"].unique()) == set(coupled_ids)

    # Perturb future sensor AND exogenous insulin/carb observations strictly after `pivot_origin = 120`
    pivot_origin = 120
    trace_future_perturbed = trace.copy()
    pert_sensor = trace_future_perturbed["cgm_displayed_mgdl"].to_numpy(dtype=float).copy()
    pert_sensor[pivot_origin + 1 :] = pert_sensor[pivot_origin + 1 :] + 220.0
    trace_future_perturbed["cgm_displayed_mgdl"] = pert_sensor
    for exo_col, bump in (("basal_u", 1.8), ("bolus_u", 12.0), ("insulin_u", 13.8), ("carbs_announced_g", 150.0)):
        arr_exo = trace_future_perturbed[exo_col].to_numpy(dtype=float).copy()
        arr_exo[pivot_origin + 1 :] = arr_exo[pivot_origin + 1 :] + bump
        trace_future_perturbed[exo_col] = arr_exo

    df_pert = evaluate_forecasters_on_trace(trace_future_perturbed, specs, eval_spec, step_minutes=5.0)

    sub_base = df_base[df_base["origin_idx"] <= pivot_origin].sort_values(["algorithm_id", "horizon_min", "origin_idx"])
    sub_pert = df_pert[df_pert["origin_idx"] <= pivot_origin].sort_values(["algorithm_id", "horizon_min", "origin_idx"])
    max_lookahead_leak = float(np.max(np.abs(sub_base["y_pred"].to_numpy() - sub_pert["y_pred"].to_numpy())))
    assert max_lookahead_leak == 0.0, f"Detected future lookahead leak: {max_lookahead_leak}"

    # Also verify step-by-step `predict_horizons` matches batch `predict_trace_batch_causal`
    for mid in coupled_ids:
        fc = create_forecaster(AlgorithmSpec(model_id=mid))
        blind = trace[["t_min", "minute_of_day", "sensor_mgdl"]].copy() if "sensor_mgdl" in trace else pd.DataFrame(
            {"t_min": t_min, "minute_of_day": np.mod(t_min, 1440.0), "sensor_mgdl": cgm_disp}
        )
        fc.fit(blind.iloc[:90], step_minutes=5.0)
        batch = fc.predict_trace_batch_causal(blind, np.array([100, 120]), (15, 30, 60), step_minutes=5.0)  # type: ignore[attr-defined]
        single_120 = fc.predict_horizons(blind.iloc[:121], (15, 30, 60), step_minutes=5.0)
        for h in (15, 30, 60):
            assert abs(float(batch[h][0][1]) - float(single_120.point_mgdl[h])) < 1e-12


def test_clean_room_privacy_boundary_on_coupled_files() -> None:
    """Ensure coupled symbolic & Lean files contain zero personal identifiers or CareLink device serials."""
    targets = [
        REPO_ROOT / "src" / "iints" / "forecasting" / "models" / "symbolic_microdynamics.py",
        *sorted(LEAN_PKG_DIR.rglob("*.lean")),
    ]
    forbidden_patterns = [
        r"\bNG\d{7}[A-Z]\b",  # Medtronic pump serial regex pattern
        r" Guardian 4 ",
        r"CareLink Pro",
    ]
    for path in targets:
        txt = path.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert not re.search(pat, txt, flags=re.IGNORECASE), f"Forbidden device/personal marker {pat} in {path}"


def test_scientific_validity_audit_and_causal_monotone_projections() -> None:
    """Verify default SDK predictors are monotone & causal, while explicit obs780g mode flags confounding."""
    # 1. Default SDK instances MUST be biophysically monotone and causally sign-valid out of the box!
    m11_default = Symbolic11pPredictor()
    m61_default = SymbolicSparse61pPredictor()
    m133_default = SymbolicContext133pPredictor()

    assert m11_default.enforce_monotone_low_glucose is True
    assert m61_default.enforce_monotone_low_glucose is True
    assert m133_default.enforce_causal_pharmacology is True
    assert m133_default.enforce_monotone_low_glucose is True

    assert m11_default.scientific_validity_report()["level_monotone_on_40_400"] is True
    assert m61_default.scientific_validity_report()["level_monotone_on_40_400"] is True
    rep133_def = m133_default.scientific_validity_report()
    assert rep133_def["level_monotone_on_40_400"] is True
    assert rep133_def["safe_for_counterfactual_intervention"] is True
    assert rep133_def["safe_for_standalone_plgs_without_kinematic_guard"] is True

    # Exact flat-glucose equilibrium fixed point across hypoglycemia & euglycemia (55, 85, 140 mg/dL)
    x_flat = np.vstack([np.full((1, 12), 55.0), np.full((1, 12), 85.0), np.full((1, 12), 140.0)])
    p11_flat = m11_default.predict_multi_horizon(x_flat)
    p61_flat = m61_default.predict_multi_horizon(x_flat)
    np.testing.assert_allclose(p11_flat[0], 55.0, atol=1e-12)
    np.testing.assert_allclose(p61_flat[0], 55.0, atol=1e-12)
    assert np.all(p11_flat[0] <= p11_flat[1]) and np.all(p11_flat[1] <= p11_flat[2])
    assert np.all(p61_flat[0] <= p61_flat[1]) and np.all(p61_flat[1] <= p61_flat[2])

    # Pearl do-calculus sign checks on default causal 133p
    x_ctx = np.zeros((2, 16, 4), dtype=np.float64)
    x_ctx[:, :, 0] = 140.0
    x_ctx[:, :, 1] = 0.075
    y_base = m133_default.predict_multi_horizon(x_ctx)
    y_do_bas = m133_default.predict_counterfactual_intervention(x_ctx, delta_basal_5m_u=0.20)
    y_do_bol = m133_default.predict_counterfactual_intervention(x_ctx, delta_bolus_5m_u=4.0)
    y_do_crb = m133_default.predict_counterfactual_intervention(x_ctx, delta_carbs_5m_g=45.0)
    assert np.all(y_do_bas <= y_base + 1e-12)
    assert np.all(y_do_bol <= y_base + 1e-12)
    assert float(y_do_bol[0, 5]) < float(y_base[0, 5]) - 5.0
    assert np.all(y_do_crb >= y_base - 1e-12)
    assert float(y_do_crb[0, 5]) > float(y_base[0, 5]) + 10.0

    # 2. Explicit observational 780G archive mode (`enforce_*=False` and `*_obs780g` in sdk2)
    m11_obs = Symbolic11pPredictor(enforce_monotone_low_glucose=False)
    m61_obs = SymbolicSparse61pPredictor(enforce_monotone_low_glucose=False)
    m133_obs = SymbolicContext133pPredictor(
        enforce_causal_pharmacology=False,
        enforce_monotone_low_glucose=False,
    )
    assert m11_obs.scientific_validity_report()["level_monotone_on_40_400"] is False
    assert m61_obs.scientific_validity_report()["level_monotone_on_40_400"] is False
    assert float(m61_obs.scientific_validity_report()["min_d_yhat_dG_below_90"]) < -0.85
    rep133_obs = m133_obs.scientific_validity_report()
    assert rep133_obs["basal_sign_causal_nonpositive"] is False
    assert rep133_obs["safe_for_counterfactual_intervention"] is False
    with pytest.raises(ValueError, match="enforce_causal_pharmacology=True"):
        m133_obs.predict_counterfactual_intervention(x_ctx, delta_basal_5m_u=0.20)

    registered = set(list_forecasters())
    assert {"symbolic_11p_obs780g", "symbolic_sparse_61p_obs780g", "symbolic_context_133p_obs780g"}.issubset(
        registered
    )


def test_physio_safe_2comp_shield_closes_hypo_holes_and_matches_lean4_0lsb() -> None:
    """Prove 0-LSB parity with Lean 4 M6 `c99PhysioSafeShieldStep`, active/falling hypo shutoff, and 2-comp PK."""
    susp_q8 = 70 * C99_Q8_SCALE        # 17920
    gb_q8 = C99_CTX_GUARD_BAND_Q8      # 29 -> 17949
    u_max_q18 = C99_CTX_MAX_BASAL_Q18  # 655360 (2.50 U)
    iob_max_q18 = 5 * C99_CTX_SCALE_INS_Q18  # 1310720 (5.0 U)

    # 1. Witness SCI-3 on legacy model-only shield at active hypoglycemia G = 68 mg/dL (17408 Q8)
    st68_q8 = symbolic_reset_q8(68 * C99_Q8_SCALE)
    fc68_q8 = list(symbolic_forecast_61p_q8(st68_q8))
    u_legacy, _ = c99_predictive_safety_shield_step(
        0, fc68_q8, 52428, suspend_q8=susp_q8, guard_band_q8=gb_q8, u_max_q18=u_max_q18, iob_max_q18=iob_max_q18
    )
    assert u_legacy == 52428  # Legacy model-only shield failed to suspend due to 61p rescue-carb rebound!

    # PhysioSafe shield closes BOTH active hypoglycemia (68 mg/dL) AND rapid unrescued descent (71 mg/dL, -3/5m)
    safe_fc = [31000 - 300 * k for k in range(12)]
    guardband_fc = [25000 - 400 * k for k in range(11)] + [17949]

    physio_cases = [
        # (s1, s2, g_cur_q8, vel_q8, u_prop_q18, fc_vec, must_zero)
        (0, 0, 17408, 0, 52428, fc68_q8, True),                  # Active hypo 68 mg/dL despite rebounding fc68!
        (131072, 131072, 71 * 256, -3 * 256, 52428, safe_fc, True),  # Falling 71 mg/dL at -3 mg/dL/5m -> kin30 = 59 <= 70.11!
        (131072, 65536, 120 * 256, 0, 100000, guardband_fc, True),   # Model forecast hits 29-LSB guard band!
        (262144, 131072, 135 * 256, 256, 131072, safe_fc, False),    # Safe euglycemic delivery
        (262144, 131072, 145 * 256, 512, 9999999, safe_fc, False),   # Runaway proposal -> capped at u_max_q18
        (900000, 380000, 160 * 256, 0, 400000, safe_fc, False),      # Near 5.0 U IOB ceiling -> capped at exact 2-comp headroom
        (100000, 100000, 125 * 256, 0, -25000, safe_fc, True),       # Negative proposal -> clamped to 0
    ]

    cmds = [
        f"physio_shield_step {s1} {s2} {gc} {vel} {up} {susp_q8} {gb_q8} {u_max_q18} {iob_max_q18} "
        + " ".join(str(v) for v in fc_v)
        for (s1, s2, gc, vel, up, fc_v, _) in physio_cases
    ]
    lean_outs = _query_lean_verifier(cmds)
    for (s1, s2, gc, vel, up, fc_v, must_zero), lout in zip(physio_cases, lean_outs):
        py_u, py_s1n, py_s2n = c99_physio_safe_shield_step(
            s1,
            s2,
            gc,
            vel,
            fc_v,
            up,
            suspend_q8=susp_q8,
            guard_band_q8=gb_q8,
            u_max_q18=u_max_q18,
            iob_max_q18=iob_max_q18,
        )
        assert py_u == int(lout["u_cmd"])          # type: ignore[arg-type]
        assert py_s1n == int(lout["s1_next"])      # type: ignore[arg-type]
        assert py_s2n == int(lout["s2_next"])      # type: ignore[arg-type]
        assert py_s1n + py_s2n == int(lout["iob_next"])  # type: ignore[arg-type]
        assert 0 <= py_u <= u_max_q18
        assert 0 <= py_s1n and 0 <= py_s2n
        assert py_s1n + py_s2n <= iob_max_q18
        if must_zero:
            assert py_u == 0
        else:
            assert py_u > 0

    # 2. Verify 2-compartment PK retention after 5.0 U bolus matches Lean theorem `1183789 > 1025979`
    shield_2c = PhysioSafePredictiveShieldQ18(max_iob_u=10.0, initial_s1_u=5.0, initial_s2_u=0.0)
    shield_1c = PredictiveSafetyShieldQ18(max_iob_u=10.0, initial_iob_u=5.0)
    for step_idx in range(6):
        r2 = shield_2c.step(140.0, 0.0, [140.0] * 12, proposed_insulin_u=0.0)
        r1 = shield_1c.step([140.0] * 12, proposed_insulin_u=0.0)
        if step_idx == 0:
            # Zero first-step bolus loss in 2-compartment depot!
            assert int(r2["iob_next_q18"]) == 5 * C99_CTX_SCALE_INS_Q18
    assert int(r2["iob_next_q18"]) == 1183789
    assert int(r1["iob_next_q18"]) == 1025979
    assert float(r2["iob_next_u"]) - float(r1["iob_next_u"]) > 0.60


def test_freestanding_ansi_c99_header_and_lean4_causal_133p_0lsb_parity() -> None:
    """Verify zero-float freestanding C99 header invariants and 0-LSB Lean 4 parity for default causal 133p."""
    c99_hdr = REPO_ROOT / "deploy" / "mcu_nostd" / "c99" / "iints_symbolic_physio_shield_mcu.h"
    assert c99_hdr.exists()
    hdr_txt = c99_hdr.read_text(encoding="utf-8")
    no_comments = re.sub(r"/\*.*?\*/", "", hdr_txt, flags=re.DOTALL)
    assert "#include <math.h>" not in no_comments
    assert not re.search(r"\b(float|double|malloc|calloc|realloc|free)\b", no_comments)
    assert "#define IINTS_SYM_PHYSIO_CLINICAL_USE 0" in no_comments
    assert "#define IINTS_SYM_PHYSIO_MEDICAL_DEVICE 0" in no_comments
    assert "iints_physio_safe_shield_step_q18" in no_comments

    # Differential 0-LSB check between Python `CAUSAL_MONO_W133_Q14` and Lean 4 `sym_ctx_causal_fp_step`
    steps = [
        (True, 55.0, 0.0, 0.0, 0.0),      # exact flat hypo equilibrium = 55 * 256 across all 12 horizons!
        (True, 140.0, 0.0, 0.0, 0.0),     # exact flat euglycemic equilibrium = 140 * 256!
        (False, 140.0, 0.25, 0.0, 0.0),   # do(+basal) -> must NEVER exceed 140 * 256!
        (False, 142.5, 0.10, 4.5, 0.0),   # do(+bolus)
        (False, 138.0, 0.08, 0.0, 55.0),  # do(+carbs)
        (False, 92.0, 0.0, 0.0, 0.0),
        (False, 71.0, 0.0, 0.0, 0.0),
    ]
    st_fp = symbolic_context_reset_fp(glucose_mgdl_to_q8(120.0), 0, 0, 0)
    cmds: List[str] = []
    py_expected: List[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for is_rst, gv, basv, bolv, crbv in steps:
        gq = glucose_mgdl_to_q8(gv)
        basq = basal_u_to_q18(basv)
        bolq = bolus_u_to_q18(bolv)
        crbq = carbs_g_to_q14(crbv)
        rf = "1" if is_rst else "0"
        cmds.append(
            f"sym_ctx_causal_fp_step {rf} "
            f"{st_fp.cgm.last} {st_fp.cgm.filter} {st_fp.cgm.velocity} "
            f"{st_fp.fast_basal_q18} {st_fp.fast_bolus_q18} {st_fp.fast_carbs_q14} "
            f"{st_fp.slow_basal_q18} {st_fp.slow_bolus_q18} {st_fp.slow_carbs_q14} "
            f"{gq} {basq} {bolq} {crbq}"
        )
        st_fp = (
            symbolic_context_reset_fp(gq, basq, bolq, crbq)
            if is_rst
            else symbolic_context_update_fp(st_fp, gq, basq, bolq, crbq)
        )
        out_q8 = symbolic_forecast_133p_q8(st_fp, w133_q14=CAUSAL_MONO_W133_Q14, b133_q8=CAUSAL_MONO_B133_Q8)
        py_expected.append(
            (
                (
                    st_fp.cgm.last,
                    st_fp.cgm.filter,
                    st_fp.cgm.velocity,
                    st_fp.fast_basal_q18,
                    st_fp.fast_bolus_q18,
                    st_fp.fast_carbs_q14,
                    st_fp.slow_basal_q18,
                    st_fp.slow_bolus_q18,
                    st_fp.slow_carbs_q14,
                ),
                out_q8,
            )
        )

    lean_res = _query_lean_verifier(cmds)
    for idx, lres in enumerate(lean_res):
        assert tuple(lres["state"]) == py_expected[idx][0]  # type: ignore[arg-type]
        assert tuple(lres["out"]) == py_expected[idx][1]    # type: ignore[arg-type]
    # Exact flat equilibrium at 55 mg/dL and 140 mg/dL, and non-increasing forecast under do(+basal)
    assert py_expected[0][1] == tuple([55 * C99_Q8_SCALE] * 12)
    assert py_expected[1][1] == tuple([140 * C99_Q8_SCALE] * 12)
    assert all(v <= 140 * C99_Q8_SCALE for v in py_expected[2][1])
