"""Grounded MedGemma 2 Results Verbalization & Visual Episode Digest for the Tauri Workbench.

Combines fast deterministic whole-trajectory mathematical extraction (5-band international
consensus TIR, Klonoff 2023 Glycemia Risk Index, Kovatchev LBGI/HBGI, contiguous excursion
episodes, and extrema-preserving trajectory keyframes) with loopback-only `LocalMedGemmaClient`
(`medgemma2`) narrative generation, lexical numerical-grounding verification, and non-treatment
governance filtering.

Safety Boundary:
- `clinical_use = False`, `medical_device = False`, `research_only = True`.
- Never computes, suggests, or alters insulin doses.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from iints.analysis.glycemic_math import glycemic_risk_indices, trapezoidal_time_in_bands
from iints.governance import guard_ai_output
from iints.research.medgemma_bridge import LocalMedGemmaClient, verify_numerical_grounding
from iints_desktop.local_ai import suppress_treatment_advice_lines
from iints_desktop.results import (
    CARB_COLUMNS,
    GLUCOSE_COLUMNS,
    INSULIN_COLUMNS,
    SAFETY_COLUMNS,
    TIME_COLUMNS,
    _first_present,
    _to_bool,
)

PROTEIN_COLUMNS = ("protein_intake_grams", "protein_intake", "protein_grams", "protein_g", "protein")
FAT_COLUMNS = ("fat_intake_grams", "fat_intake", "fat_grams", "fat_g", "fat")
IOB_COLUMNS = ("patient_iob_units", "iob_units", "insulin_on_board", "iob")
COB_COLUMNS = ("patient_cob_grams", "cob_grams", "carbs_on_board", "cob")


def _gri_zone(gri_value: float) -> tuple[str, str]:
    """Map Glycemia Risk Index `[0, 100]` to Klonoff et al. (2023) clinical research zones A–E."""
    if gri_value <= 20.0:
        return "A", "Zone A (0–20)"
    if gri_value <= 40.0:
        return "B", "Zone B (21–40)"
    if gri_value <= 60.0:
        return "C", "Zone C (41–60)"
    if gri_value <= 80.0:
        return "D", "Zone D (61–80)"
    return "E", "Zone E (81–100)"


def _extract_contiguous_episodes(
    times: list[float],
    values: list[float],
    predicate: Any,
    *,
    mode: str,
    max_episodes: int = 6,
) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    start_idx: int | None = None
    for idx, val in enumerate(values):
        active = bool(predicate(val))
        if active and start_idx is None:
            start_idx = idx
        elif not active and start_idx is not None:
            episodes.append(_summarize_slice(times, values, start_idx, idx - 1, mode=mode))
            start_idx = None
    if start_idx is not None:
        episodes.append(_summarize_slice(times, values, start_idx, len(values) - 1, mode=mode))
    return episodes[:max_episodes]


def _summarize_slice(
    times: list[float],
    values: list[float],
    i0: int,
    i1: int,
    *,
    mode: str,
) -> dict[str, Any]:
    seg_vals = values[i0 : i1 + 1]
    t0 = float(times[i0])
    t1 = float(times[i1])
    dt_step = float(times[1] - times[0]) if len(times) >= 2 and times[1] > times[0] else 5.0
    dur = max(dt_step, t1 - t0 + dt_step)
    extremum = min(seg_vals) if mode == "hypo" else (max(seg_vals) if mode == "hyper" else seg_vals[0])
    return {
        "start_min": round(t0, 1),
        "end_min": round(t1, 1),
        "duration_min": round(dur, 1),
        "samples": int(i1 - i0 + 1),
        "extremum_mgdl": round(float(extremum), 1),
    }


def _extrema_preserving_indices(n: int, max_points: int, must_keep: set[int]) -> list[int]:
    if n <= max_points:
        return list(range(n))
    stride = max(1, math.ceil(n / max(2, max_points)))
    base = set(range(0, n, stride))
    base.add(0)
    base.add(n - 1)
    for idx in must_keep:
        if 0 <= idx < n:
            base.add(idx)
    return sorted(base)


def build_visual_episode_digest(
    csv_path: str | Path,
    *,
    max_trace_points: int = 288,
) -> dict[str, Any]:
    """Compute a complete, deterministic visual & statistical digest over the entire CSV."""
    import numpy as np
    import pandas as pd

    path = Path(csv_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Results CSV not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Results CSV contains zero rows.")

    time_col = _first_present(df.columns, (*TIME_COLUMNS, "t_min"))
    glucose_col = _first_present(df.columns, GLUCOSE_COLUMNS)
    if glucose_col is None:
        raise ValueError("No supported glucose column found in results CSV.")

    carb_col = _first_present(df.columns, CARB_COLUMNS)
    prot_col = _first_present(df.columns, PROTEIN_COLUMNS)
    fat_col = _first_present(df.columns, FAT_COLUMNS)
    ins_col = _first_present(df.columns, INSULIN_COLUMNS)
    iob_col = _first_present(df.columns, IOB_COLUMNS)
    cob_col = _first_present(df.columns, COB_COLUMNS)
    safety_col = _first_present(df.columns, SAFETY_COLUMNS)

    g_series = pd.to_numeric(df[glucose_col], errors="coerce")
    valid_mask = g_series.notna() & (g_series > 0)
    if not bool(valid_mask.any()):
        raise ValueError(f"Column '{glucose_col}' contains no positive numeric glucose readings.")

    sub = df.loc[valid_mask].reset_index(drop=True)
    g_arr = pd.to_numeric(sub[glucose_col], errors="coerce").to_numpy(dtype=float)
    n_rows = int(len(g_arr))

    # Extract monotonic minutes axis when available, else 5.0-min synthetic sample grid
    time_is_minutes = False
    if time_col is not None:
        t_num = pd.to_numeric(sub[time_col], errors="coerce")
        if t_num.notna().all() and str(time_col).lower() in {"time_minutes", "t_min", "minute", "minutes", "time"}:
            t_arr = t_num.to_numpy(dtype=float)
            time_is_minutes = True
        else:
            ts = pd.to_datetime(sub[time_col], errors="coerce", utc=True)
            if ts.notna().all() and len(ts) >= 2:
                t_arr = ((ts - ts.iloc[0]).dt.total_seconds() / 60.0).to_numpy(dtype=float)
                time_is_minutes = True
            else:
                t_arr = (5.0 * np.arange(n_rows, dtype=float))
    else:
        t_arr = 5.0 * np.arange(n_rows, dtype=float)

    carbs_arr = pd.to_numeric(sub[carb_col], errors="coerce").fillna(0.0).to_numpy(dtype=float) if carb_col else np.zeros(n_rows)
    prot_arr = pd.to_numeric(sub[prot_col], errors="coerce").fillna(0.0).to_numpy(dtype=float) if prot_col else np.zeros(n_rows)
    fat_arr = pd.to_numeric(sub[fat_col], errors="coerce").fillna(0.0).to_numpy(dtype=float) if fat_col else np.zeros(n_rows)
    ins_arr = pd.to_numeric(sub[ins_col], errors="coerce").fillna(0.0).to_numpy(dtype=float) if ins_col else np.zeros(n_rows)
    iob_arr = pd.to_numeric(sub[iob_col], errors="coerce").fillna(0.0).to_numpy(dtype=float) if iob_col else np.zeros(n_rows)
    cob_arr = pd.to_numeric(sub[cob_col], errors="coerce").fillna(0.0).to_numpy(dtype=float) if cob_col else np.zeros(n_rows)
    safety_arr = sub[safety_col].map(_to_bool).to_numpy(dtype=bool) if safety_col else np.zeros(n_rows, dtype=bool)

    # 5-band international consensus percentages (continuous trapezoidal if strictly increasing minutes, else sample fraction)
    strictly_increasing = bool(n_rows >= 2 and np.all(np.diff(t_arr) > 0))
    if time_is_minutes and strictly_increasing:
        try:
            bands_raw = trapezoidal_time_in_bands(t_arr, g_arr, max_gap_minutes=20.0)
            vlow_pct = float(bands_raw["vlow_lt_54_pct"])
            low_pct = float(bands_raw["low_54_70_pct"])
            tir_pct = float(bands_raw["tir_70_180_pct"])
            high_pct = float(bands_raw["high_180_250_pct"])
            vhigh_pct = float(bands_raw["vhigh_gt_250_pct"])
            tbr70_pct = vlow_pct + low_pct
            tar180_pct = high_pct + vhigh_pct
            integration_method = "trapezoidal_continuous_time"
        except ValueError:
            strictly_increasing = False

    if not (time_is_minutes and strictly_increasing):
        vlow_pct = 100.0 * float(np.mean(g_arr < 54.0))
        low_pct = 100.0 * float(np.mean((g_arr >= 54.0) & (g_arr < 70.0)))
        tir_pct = 100.0 * float(np.mean((g_arr >= 70.0) & (g_arr <= 180.0)))
        high_pct = 100.0 * float(np.mean((g_arr > 180.0) & (g_arr <= 250.0)))
        vhigh_pct = 100.0 * float(np.mean(g_arr > 250.0))
        tbr70_pct = vlow_pct + low_pct
        tar180_pct = high_pct + vhigh_pct
        integration_method = "sample_fraction"

    gri = min(100.0, max(0.0, 3.0 * vlow_pct + 2.4 * low_pct + 1.6 * vhigh_pct + 0.8 * high_pct))
    gri_zone_letter, gri_zone_label = _gri_zone(gri)
    risk = glycemic_risk_indices(g_arr)

    mean_g = float(np.mean(g_arr))
    sd_g = float(np.std(g_arr, ddof=1)) if n_rows >= 2 else 0.0
    cv_pct = (100.0 * sd_g / mean_g) if mean_g > 0 else 0.0
    gmi_pct = 3.31 + 0.02392 * mean_g

    nadir_idx = int(np.argmin(g_arr))
    peak_idx = int(np.argmax(g_arr))
    nadir_mgdl = float(g_arr[nadir_idx])
    peak_mgdl = float(g_arr[peak_idx])
    nadir_t = float(t_arr[nadir_idx])
    peak_t = float(t_arr[peak_idx])
    duration_min = float(t_arr[-1] - t_arr[0]) if n_rows >= 2 else 0.0

    t_list = [float(x) for x in t_arr.tolist()]
    g_list = [float(x) for x in g_arr.tolist()]
    hypo_episodes = _extract_contiguous_episodes(t_list, g_list, lambda v: v < 70.0, mode="hypo")
    hyper_episodes = _extract_contiguous_episodes(t_list, g_list, lambda v: v > 180.0, mode="hyper")
    safety_episodes = _extract_contiguous_episodes(
        t_list,
        [1.0 if b else 0.0 for b in safety_arr.tolist()],
        lambda v: v > 0.5,
        mode="safety",
    )

    meal_indices = [i for i in range(n_rows) if carbs_arr[i] > 0.1 or prot_arr[i] > 0.5 or fat_arr[i] > 0.5]
    meal_events = [
        {
            "time_min": round(float(t_arr[i]), 1),
            "glucose_mgdl": round(float(g_arr[i]), 1),
            "carbs_g": round(float(carbs_arr[i]), 1),
            "protein_g": round(float(prot_arr[i]), 1),
            "fat_g": round(float(fat_arr[i]), 1),
        }
        for i in meal_indices[:8]
    ]

    keyframes: list[dict[str, Any]] = [
        {
            "kind": "nadir",
            "time_min": round(nadir_t, 1),
            "glucose_mgdl": round(nadir_mgdl, 1),
            "label": f"Min {nadir_mgdl:.0f} mg/dL",
        },
        {
            "kind": "peak",
            "time_min": round(peak_t, 1),
            "glucose_mgdl": round(peak_mgdl, 1),
            "label": f"Piek {peak_mgdl:.0f} mg/dL",
        },
    ]
    for m in meal_events[:5]:
        macro_tag = f"{m['carbs_g']:.0f}g KH"
        if m["protein_g"] > 0 or m["fat_g"] > 0:
            macro_tag += f" +{m['protein_g']:.0f}P/{m['fat_g']:.0f}V"
        keyframes.append(
            {
                "kind": "meal",
                "time_min": m["time_min"],
                "glucose_mgdl": m["glucose_mgdl"],
                "label": macro_tag,
            }
        )
    for s_ep in safety_episodes[:4]:
        # Match nearest sample index for marker y-coordinate
        idx_near = int(np.argmin(np.abs(t_arr - float(s_ep["start_min"]))))
        keyframes.append(
            {
                "kind": "safety",
                "time_min": s_ep["start_min"],
                "glucose_mgdl": round(float(g_arr[idx_near]), 1),
                "label": f"Guard ({s_ep['duration_min']:.0f}m)",
            }
        )
    keyframes.sort(key=lambda item: float(item["time_min"]))

    must_keep = {nadir_idx, peak_idx, *meal_indices[:12]}
    keep_idx = _extrema_preserving_indices(n_rows, max(40, int(max_trace_points)), must_keep)
    trace = [
        {
            "t_min": round(float(t_arr[i]), 2),
            "glucose_mgdl": round(float(g_arr[i]), 2),
            "carbs_g": round(float(carbs_arr[i]), 2),
            "insulin_u": round(float(ins_arr[i]), 4),
            "iob_u": round(float(iob_arr[i]), 3),
            "cob_g": round(float(cob_arr[i]), 2),
            "safety": bool(safety_arr[i]),
        }
        for i in keep_idx
    ]

    return {
        "csv_path": str(path),
        "row_count": n_rows,
        "glucose_column": glucose_col,
        "time_column": time_col or "sample_index_5m",
        "time_is_minutes": time_is_minutes,
        "integration_method": integration_method,
        "duration_min": round(duration_min, 1),
        "summary": {
            "mean_mgdl": round(mean_g, 1),
            "sd_mgdl": round(sd_g, 1),
            "cv_pct": round(cv_pct, 1),
            "gmi_pct": round(gmi_pct, 2),
            "min_mgdl": round(nadir_mgdl, 1),
            "nadir_time_min": round(nadir_t, 1),
            "max_mgdl": round(peak_mgdl, 1),
            "peak_time_min": round(peak_t, 1),
            "gri": round(gri, 1),
            "gri_zone": gri_zone_letter,
            "gri_zone_label": gri_zone_label,
            "lbgi": round(float(risk["lbgi"]), 2),
            "hbgi": round(float(risk["hbgi"]), 2),
            "bgri": round(float(risk["bgri"]), 2),
            "total_carbs_g": round(float(np.sum(carbs_arr)), 1),
            "total_protein_g": round(float(np.sum(prot_arr)), 1),
            "total_fat_g": round(float(np.sum(fat_arr)), 1),
            "total_insulin_u": round(float(np.sum(ins_arr)), 2),
            "safety_episode_count": len(safety_episodes),
            "safety_sample_count": int(np.sum(safety_arr)),
        },
        "bands": {
            "vlow_lt54_pct": round(vlow_pct, 1),
            "low_54_69_pct": round(low_pct, 1),
            "tbr_lt70_pct": round(tbr70_pct, 1),
            "tir_70_180_pct": round(tir_pct, 1),
            "high_181_250_pct": round(high_pct, 1),
            "vhigh_gt250_pct": round(vhigh_pct, 1),
            "tar_gt180_pct": round(tar180_pct, 1),
        },
        "episodes": {
            "hypo_lt70": hypo_episodes,
            "hyper_gt180": hyper_episodes,
            "meals": meal_events,
            "safety_clusters": safety_episodes,
        },
        "keyframes": keyframes,
        "trace": trace,
    }


def _build_deterministic_briefing(digest: dict[str, Any], *, language: str = "nl") -> dict[str, Any]:
    s = digest["summary"]
    b = digest["bands"]
    eps = digest["episodes"]
    nl = str(language).strip().lower().startswith("nl")

    if nl:
        tir_state = "voldoet aan de >70% consensusrichtlijn" if b["tir_70_180_pct"] >= 70.0 else "ligt onder de >70% consensusrichtlijn"
        hypo_state = "zonder tijd onder 70 mg/dL (0.0%)" if b["tbr_lt70_pct"] == 0.0 else f"met {b['tbr_lt70_pct']:.1f}% tijd onder 70 mg/dL ({b['vlow_lt54_pct']:.1f}% <54 mg/dL)"
        headline = (
            f"TIR {b['tir_70_180_pct']:.1f}% ({tir_state}), {hypo_state} en Glycemia Risk Index {s['gri']:.1f} ({s['gri_zone_label']})."
        )
        exec_summary = (
            f"Over {digest['duration_min']:.1f} minuten ({digest['row_count']} meetpunten) bedroeg de gemiddelde glucose "
            f"{s['mean_mgdl']:.1f} mg/dL (CV {s['cv_pct']:.1f}%, bereik {s['min_mgdl']:.1f}–{s['max_mgdl']:.1f} mg/dL). "
            f"Het laagste punt viel op {s['nadir_time_min']:.1f} min ({s['min_mgdl']:.1f} mg/dL) en de hoogste piek op "
            f"{s['peak_time_min']:.1f} min ({s['max_mgdl']:.1f} mg/dL)."
        )
        cards = [
            {
                "phase": "Glykemische balans & variabiliteit",
                "observation": (
                    f"TIR (70–180 mg/dL): {b['tir_70_180_pct']:.1f}%, TAR (>180 mg/dL): {b['tar_gt180_pct']:.1f}%, "
                    f"LBGI: {s['lbgi']:.2f}, HBGI: {s['hbgi']:.2f}."
                ),
                "hypothesis": (
                    "Lage variabiliteit (CV <= 36%)" if s["cv_pct"] <= 36.0 else "Verhoogde schommeling (CV > 36%); controleer postprandiale pieken of regelevaluatie rond sensorstoringen."
                ),
            },
            {
                "phase": "Maaltijden, excursies & veiligheidsbewaking",
                "observation": (
                    f"{len(eps['meals'])} geregistreerde maaltijd(en) ({s['total_carbs_g']:.1f} g KH), "
                    f"{len(eps['hypo_lt70'])} hypo-episode(s), {len(eps['hyper_gt180'])} hyper-episode(s) en "
                    f"{s['safety_episode_count']} geclusterde veiligheidsactivatie(s)."
                ),
                "hypothesis": (
                    "Geclusterde veiligheidsrijen vertegenwoordigen aaneengesloten bewakingsvensters (bijv. PLGS/PISA-quarantaine), geen losse fouten."
                ),
            },
        ]
        checks = [
            f"Inspecteer het tijdstip rond de piek op {s['peak_time_min']:.1f} min ({s['max_mgdl']:.1f} mg/dL) in het compartimentenmodel.",
            f"Controleer de marge rond het minimum op {s['nadir_time_min']:.1f} min ({s['min_mgdl']:.1f} mg/dL) en eventuele IOB-opbouw.",
            "Vergelijk deze run deterministisch met hetzelfde seed onder WhiteBoxAIDPumpAlgorithm preset 'nextgen_v3'.",
        ]
    else:
        tir_state = "meets the >70% consensus target" if b["tir_70_180_pct"] >= 70.0 else "is below the >70% consensus target"
        hypo_state = "with 0.0% time below 70 mg/dL" if b["tbr_lt70_pct"] == 0.0 else f"with {b['tbr_lt70_pct']:.1f}% time below 70 mg/dL ({b['vlow_lt54_pct']:.1f}% <54 mg/dL)"
        headline = (
            f"TIR {b['tir_70_180_pct']:.1f}% ({tir_state}), {hypo_state}, and Glycemia Risk Index {s['gri']:.1f} ({s['gri_zone_label']})."
        )
        exec_summary = (
            f"Across {digest['duration_min']:.1f} minutes ({digest['row_count']} samples), mean glucose was "
            f"{s['mean_mgdl']:.1f} mg/dL (CV {s['cv_pct']:.1f}%, range {s['min_mgdl']:.1f}–{s['max_mgdl']:.1f} mg/dL). "
            f"Nadir occurred at {s['nadir_time_min']:.1f} min ({s['min_mgdl']:.1f} mg/dL) and peak at {s['peak_time_min']:.1f} min ({s['max_mgdl']:.1f} mg/dL)."
        )
        cards = [
            {
                "phase": "Glycemic distribution & risk",
                "observation": (
                    f"TIR (70–180): {b['tir_70_180_pct']:.1f}%, TAR (>180): {b['tar_gt180_pct']:.1f}%, "
                    f"LBGI: {s['lbgi']:.2f}, HBGI: {s['hbgi']:.2f}."
                ),
                "hypothesis": (
                    "Coefficient of variation is within the <=36% reference stability band."
                    if s["cv_pct"] <= 36.0
                    else "Elevated glycemic variability (CV > 36%); inspect postprandial excursions and sensor fault windows."
                ),
            },
            {
                "phase": "Meals, excursions & safety guard",
                "observation": (
                    f"{len(eps['meals'])} meal event(s) ({s['total_carbs_g']:.1f} g CHO), "
                    f"{len(eps['hypo_lt70'])} hypo episode(s), {len(eps['hyper_gt180'])} hyper episode(s), and "
                    f"{s['safety_episode_count']} contiguous safety cluster(s)."
                ),
                "hypothesis": "Contiguous safety-triggered samples represent sustained guard windows rather than isolated faults.",
            },
        ]
        checks = [
            f"Inspect compartment fluxes around the peak at {s['peak_time_min']:.1f} min ({s['max_mgdl']:.1f} mg/dL).",
            f"Verify IOB headroom preceding the nadir at {s['nadir_time_min']:.1f} min ({s['min_mgdl']:.1f} mg/dL).",
            "Compare deterministically against the same seed under WhiteBoxAIDPumpAlgorithm preset 'nextgen_v3'.",
        ]

    return {
        "headline": headline,
        "executive_summary": exec_summary,
        "phase_cards": cards,
        "next_checks": checks,
    }


def _sanitize_text_block(text: str, digest_context: dict[str, Any]) -> tuple[str, list[float], int]:
    guarded = guard_ai_output(str(text or "").strip(), source="desktop_medgemma_results")
    cleaned, advice_removed = suppress_treatment_advice_lines(guarded.text)
    ungrounded = verify_numerical_grounding(cleaned, digest_context, rel_tol=0.02, abs_tol=0.2)
    return cleaned, ungrounded, advice_removed


def explain_results_with_medgemma(
    csv_path: str | Path,
    *,
    host: str = "http://127.0.0.1:11434",
    model: str | None = None,
    language: str = "nl",
    digest_only: bool = False,
    question: str | None = None,
) -> dict[str, Any]:
    """Build deterministic visual digest and optionally generate a numerically grounded MedGemma 2 explanation."""
    digest = build_visual_episode_digest(csv_path)
    lang = "nl" if str(language).strip().lower().startswith("nl") else "en"
    det = _build_deterministic_briefing(digest, language=lang)

    base_payload: dict[str, Any] = {
        "research_only": True,
        "clinical_use": False,
        "medical_device": False,
        "language": lang,
        "digest": digest,
        "deterministic_briefing": det,
    }
    if digest_only:
        return {
            **base_payload,
            "ai_status": "digest_only",
            "ai_status_message": (
                "Deterministische visuele analyse geladen. Klik op 'Verklaar met MedGemma 2' voor lokale AI-uitleg."
                if lang == "nl"
                else "Deterministic visual digest loaded. Click 'Explain with MedGemma 2' for local AI narration."
            ),
            "model_used": "deterministic_sdk_engine",
            "is_numerically_grounded": True,
            "ungrounded_numbers": [],
            "suppressed_advice_count": 0,
            "explanation": det,
        }

    req_model = (model or "").strip() or None
    strict_medgemma = req_model is None or "medgemma2" in req_model.lower()
    digest_for_prompt = {
        "duration_min": digest["duration_min"],
        "row_count": digest["row_count"],
        "summary": digest["summary"],
        "bands": digest["bands"],
        "episodes": digest["episodes"],
    }

    try:
        client = LocalMedGemmaClient(
            base_url=host or "http://127.0.0.1:11434",
            model=req_model,
            timeout_seconds=180.0,
            strict_medgemma2_only=strict_medgemma,
        )
        lang_instr = "Schrijf uitsluitend in helder wetenschappelijk Nederlands." if lang == "nl" else "Write strictly in clear scientific English."
        sys_prompt = (
            "You are MedGemma 2 acting as an offline scientific simulation results explainer inside the IINTS-AF Research Workbench "
            "(clinical_use=False, medical_device=False). "
            f"{lang_instr} "
            "RULES: (1) Quote ONLY exact numbers present in AUTHORITATIVE_DIGEST; never calculate or invent new numbers. "
            "(2) Never give clinical, diagnostic, or insulin dosing adjustment advice. "
            "(3) Separate deterministic observations from testable hypotheses. "
            "Return ONLY a JSON object with keys: "
            '{"headline": str, "executive_summary": str, "phase_cards": [{"phase": str, "observation": str, "hypothesis": str}], "next_checks": [str]}.'
        )
        q_line = f"\nExtra onderzoeksvraag: {question.strip()}" if (question and question.strip()) else ""
        usr_prompt = f"AUTHORITATIVE_DIGEST:\n{digest_for_prompt}{q_line}"
        parsed, resolved_model, elapsed_s = client.generate_json(
            sys_prompt,
            usr_prompt,
            temperature=0.0,
            max_tokens=700,
        )

        all_ungrounded: list[float] = []
        total_advice_removed = 0

        headline, ug_h, adv_h = _sanitize_text_block(str(parsed.get("headline") or det["headline"]), digest_for_prompt)
        exec_sum, ug_e, adv_e = _sanitize_text_block(str(parsed.get("executive_summary") or det["executive_summary"]), digest_for_prompt)
        all_ungrounded.extend([*ug_h, *ug_e])
        total_advice_removed += adv_h + adv_e

        raw_cards = parsed.get("phase_cards") if isinstance(parsed.get("phase_cards"), list) else []
        clean_cards: list[dict[str, str]] = []
        for item in raw_cards[:4]:
            if not isinstance(item, dict):
                continue
            ph = str(item.get("phase") or "Analyse").strip()
            obs, ug_o, adv_o = _sanitize_text_block(str(item.get("observation") or ""), digest_for_prompt)
            hyp, ug_y, adv_y = _sanitize_text_block(str(item.get("hypothesis") or ""), digest_for_prompt)
            all_ungrounded.extend([*ug_o, *ug_y])
            total_advice_removed += adv_o + adv_y
            if obs or hyp:
                clean_cards.append({"phase": ph, "observation": obs, "hypothesis": hyp})
        if not clean_cards:
            clean_cards = det["phase_cards"]

        raw_checks = parsed.get("next_checks") if isinstance(parsed.get("next_checks"), list) else []
        clean_checks: list[str] = []
        for chk in raw_checks[:5]:
            txt, ug_c, adv_c = _sanitize_text_block(str(chk), digest_for_prompt)
            all_ungrounded.extend(ug_c)
            total_advice_removed += adv_c
            if txt:
                clean_checks.append(txt)
        if not clean_checks:
            clean_checks = det["next_checks"]

        is_grounded = len(all_ungrounded) == 0
        # If MedGemma invented numbers in headline/executive_summary, fall back cleanly to deterministic prose for that field
        if ug_h:
            headline = det["headline"]
        if ug_e:
            exec_sum = det["executive_summary"]

        return {
            **base_payload,
            "ai_status": "medgemma_ready",
            "ai_status_message": (
                f"Verwoord door {resolved_model} in {elapsed_s:.1f}s · 100% gecontroleerd tegen deterministische SDK-telemetrie."
                if lang == "nl"
                else f"Narrated by {resolved_model} in {elapsed_s:.1f}s · verified against deterministic SDK telemetry."
            ),
            "model_used": resolved_model,
            "elapsed_seconds": round(elapsed_s, 2),
            "is_numerically_grounded": is_grounded,
            "ungrounded_numbers": all_ungrounded,
            "suppressed_advice_count": total_advice_removed,
            "explanation": {
                "headline": headline,
                "executive_summary": exec_sum,
                "phase_cards": clean_cards,
                "next_checks": clean_checks,
            },
        }
    except Exception as exc:
        err_str = str(exc)
        not_installed = "medgemma2" in err_str.lower() and ("niet geïnstalleerd" in err_str.lower() or "not in installed" in err_str.lower())
        status_code = "medgemma2_not_installed" if not_installed else "ollama_unavailable"
        msg_nl = (
            "MedGemma 2 ('medgemma2') staat nog niet klaar in D:\\AI\\Ollama-models (gemma4:12b wordt bewust met rust gelaten). "
            "De volledige visuele analyse en deterministische Nederlandse uitleg staan hieronder al live; start D:\\AI\\download_en_start_medgemma2.bat zodra je neurale MedGemma 2-tekst wilt."
            if not_installed
            else f"Lokale MedGemma 2 nu niet bereikbaar ({err_str}). Deterministische SDK-uitleg en visualisaties worden getoond."
        )
        msg_en = (
            "MedGemma 2 ('medgemma2') is not yet installed in D:\\AI\\Ollama-models. Showing deterministic SDK explanation and full visualizations."
            if not_installed
            else f"Local MedGemma 2 unavailable ({err_str}). Showing deterministic SDK explanation and visualizations."
        )
        return {
            **base_payload,
            "ai_status": status_code,
            "ai_status_message": msg_nl if lang == "nl" else msg_en,
            "model_used": "deterministic_sdk_fallback",
            "is_numerically_grounded": True,
            "ungrounded_numbers": [],
            "suppressed_advice_count": 0,
            "explanation": det,
        }
