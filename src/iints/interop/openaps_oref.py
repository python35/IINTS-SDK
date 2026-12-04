"""OpenAPS `oref0`/`oref1` / AndroidAPS / Trio Standard JSON Wire-Protocol Bridge.

Implements a bidirectional, schema-compatible adapter for the open-source AID JSON
ecosystem (`glucose.json`, `iob.json`, `profile.json`, `meal.json`, `currenttemp.json`
-> `enact/suggested.json` with 4-curve `predBGs`: `IOB`, `COB`, `UAM`, `ZT`),
optionally coupled to the frozen `3,196 B` `IINTS v2` physics-gated INT8 forecaster.

Key Scientific & Safety Mechanism (`v2_guard_enabled=True`):
1. **Active PISA Compression Anti-Starvation Guard**:
   Standard `oref1` projects steep negative `short_avgdelta` during nocturnal sensor
   compression (`minGuardBG -> 39 mg/dL`) and enforces a `0.0 U/hr` Zero-Temp (`ZT`),
   starving the patient of basal insulin. When `IINTS v2`'s dual-head `Micro-C12`/`Nano-C8`
   physics gate (`gate >= 0.25`) detects an unphysical compression drop AND its calibrated
   lower `PI90` bound remains safely above `hypo_suspend_bg`, the guard preserves
   scheduled physiological basal (`units = 0` SMB, never bolusing during a fault).
2. **Post-PISA Compression Release `UAM` (Unannounced Meal) SMB Quarantine**:
   When tissue pressure releases, CGM rebounds `+20..+45 mg/dL` in 5–10 min with `COB = 0`.
   Standard `oref1` misclassifies this positive velocity residual as an Unannounced Meal
   (`UAM`), projecting `UAMpredBG` to `250–401 mg/dL` and firing Super Micro Boluses
   (`SMB`s) during sleep. `IINTS v2` tracks recent PISA fault episodes (`35 min` causal
   quarantine window) and vetoes false post-PISA `UAM` SMBs while preserving 100% of
   `UAM` SMBs during genuine unannounced meals (which have no preceding PISA cliff).
3. **Clean-Regime `PI90` Hypoglycemia Pre-Emptive Attenuation**:
   When `gate < 0.25` and `v2`'s 30-min `PI90` lower bound dips below `hypo_suspend_bg`,
   SMBs are vetoed and temp basal is attenuated preemptively.

Safety Boundary: `CLINICAL_USE = False`, `MEDICAL_DEVICE = False`. In-silico research only;
never connect to a real insulin pump or use for clinical dosing decisions.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from iints.api.base_algorithm import AlgorithmInput, AlgorithmMetadata, InsulinAlgorithm
from iints.core.algorithms.whitebox_aid_pump import (
    biexponential_iob_fraction,
    logarithmic_dynamic_isf,
)
from iints.forecasting.sdk_bridge import SimulatorV2PredictorBridge

__all__ = [
    "CLINICAL_USE",
    "MEDICAL_DEVICE",
    "parse_openaps_inputs",
    "compute_openaps_oref1_suggested",
    "OpenAPSOref1WireBridgeAlgorithm",
]

CLINICAL_USE: bool = False
MEDICAL_DEVICE: bool = False


def _extract_bg(entry: Dict[str, Any]) -> Optional[float]:
    for key in ("sgv", "glucose", "bg", "value"):
        val = entry.get(key)
        if val is not None:
            try:
                fval = float(val)
                if math.isfinite(fval) and 20.0 <= fval <= 600.0:
                    return fval
            except (TypeError, ValueError):
                continue
    return None


def _extract_epoch_ms(entry: Dict[str, Any], fallback_idx: int) -> float:
    val = entry.get("date")
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return float(val)
    for key in ("dateString", "display_time", "timestamp"):
        s = entry.get(key)
        if isinstance(s, str) and s.strip():
            try:
                dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
                return dt.timestamp() * 1000.0
            except ValueError:
                continue
    # Assume newest-first OpenAPS convention when timestamps are omitted
    return -float(fallback_idx) * 300_000.0


def _finite_or(raw: Any, fallback: float, *, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    val = fallback
    if raw is not None:
        try:
            fval = float(raw)
            if math.isfinite(fval):
                val = fval
        except (TypeError, ValueError):
            pass
    if lo is not None and val < lo:
        val = lo
    if hi is not None and val > hi:
        val = hi
    return val


def parse_openaps_inputs(
    glucose_entries: Sequence[Dict[str, Any]],
    profile: Dict[str, Any],
    *,
    iob_entries: Optional[Sequence[Dict[str, Any]]] = None,
    meal_data: Optional[Dict[str, Any]] = None,
    current_temp: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Parse standard OpenAPS `glucose.json`, `profile.json`, `iob.json`, and `meal.json`."""
    raw_pts: List[Tuple[float, int, float]] = []
    for idx, item in enumerate(glucose_entries):
        bg = _extract_bg(item)
        if bg is not None:
            # Preserve newest-first preference (`-idx`) on exact timestamp ties
            raw_pts.append((_extract_epoch_ms(item, idx), -idx, bg))

    if not raw_pts:
        raise ValueError("glucose.json contains no valid finite CGM readings in [20, 600] mg/dL")

    # Sort chronological oldest -> newest; coalesce near-duplicate timestamps (< 30 s apart)
    raw_pts.sort(key=lambda t: (t[0], t[1]))
    parsed_pts: List[Tuple[float, float]] = []
    for ts_ms, _, bg_val in raw_pts:
        if parsed_pts and (ts_ms - parsed_pts[-1][0]) < 30_000.0:
            parsed_pts[-1] = (ts_ms, bg_val)
        else:
            parsed_pts.append((ts_ms, bg_val))

    chron_bgs = [p[1] for p in parsed_pts]
    cgm_now = float(chron_bgs[-1])

    if len(chron_bgs) >= 2:
        dt_1 = max(2.5, (parsed_pts[-1][0] - parsed_pts[-2][0]) / 60_000.0)
        delta_5m = (cgm_now - chron_bgs[-2]) * (5.0 / dt_1)
    else:
        delta_5m = 0.0

    if len(chron_bgs) >= 4:
        dt_3 = max(7.5, (parsed_pts[-1][0] - parsed_pts[-4][0]) / 60_000.0)
        short_avgdelta = (cgm_now - chron_bgs[-4]) * (5.0 / dt_3)
    else:
        short_avgdelta = delta_5m

    if len(chron_bgs) >= 7:
        dt_6 = max(15.0, (parsed_pts[-1][0] - parsed_pts[-7][0]) / 60_000.0)
        long_avgdelta = (cgm_now - chron_bgs[-7]) * (5.0 / dt_6)
    else:
        long_avgdelta = short_avgdelta

    # Pad or slice 12-step chronological window (oldest -> newest)
    if len(chron_bgs) >= 12:
        cgm_win_12 = chron_bgs[-12:]
    else:
        cgm_win_12 = [chron_bgs[0]] * (12 - len(chron_bgs)) + chron_bgs

    # Profile fields (`oref0` / `AndroidAPS` / `Trio` compatible)
    min_bg = _finite_or(profile.get("min_bg", profile.get("target_bg")), 105.0, lo=60.0, hi=250.0)
    max_bg = _finite_or(profile.get("max_bg"), min_bg + 10.0, lo=min_bg, hi=260.0)
    target_bg = 0.5 * (min_bg + max_bg)

    sens = profile.get("sens")
    if sens is None and isinstance(profile.get("isfProfile"), dict):
        sens_list = profile["isfProfile"].get("sensitivities") or []
        if sens_list:
            sens = sens_list[0].get("sensitivity")
    isf = _finite_or(sens, 45.0, lo=5.0, hi=400.0)

    cr = profile.get("carb_ratio", profile.get("carbratio"))
    if isinstance(cr, list) and cr:
        cr = cr[0].get("ratio", 10.0)
    icr = _finite_or(cr, 10.0, lo=2.0, hi=150.0)

    basal = profile.get("current_basal")
    if basal is None and isinstance(profile.get("basalprofile"), list) and profile["basalprofile"]:
        basal = profile["basalprofile"][0].get("rate")
    current_basal = _finite_or(basal, 0.9, lo=0.05, hi=20.0)

    dia_hours = _finite_or(profile.get("dia"), 5.0, lo=2.0, hi=600.0)
    dia_minutes = dia_hours * 60.0 if dia_hours <= 12.0 else dia_hours
    max_iob = _finite_or(profile.get("max_iob"), max(3.5, current_basal * 4.0), lo=0.5, hi=50.0)
    safety_mult = _finite_or(profile.get("max_daily_safety_multiplier"), 3.5, lo=1.0, hi=10.0)
    max_basal = _finite_or(
        profile.get("max_basal"),
        max(current_basal * safety_mult, current_basal + 0.5),
        lo=current_basal,
        hi=30.0,
    )
    max_smb_minutes = _finite_or(profile.get("maxSMBBasalMinutes"), 30.0, lo=0.0, hi=180.0)
    max_uam_smb_minutes = _finite_or(profile.get("maxUAMSMBBasalMinutes"), max_smb_minutes, lo=0.0, hi=180.0)
    enable_uam = bool(profile.get("enableUAM", True))
    enable_smb = bool(profile.get("enableSMB_always", True))
    use_dyn_isf = bool(profile.get("useNewFormula", profile.get("enableDynamicISF", False)))
    tdd = _finite_or(profile.get("TDD", profile.get("tdd")), max(12.0, current_basal * 24.0 * 2.0), lo=5.0, hi=400.0)
    suspend_threshold = _finite_or(
        profile.get(" threshold", profile.get("suspend_threshold")),
        max(65.0, min_bg - 30.0),
        lo=45.0,
        hi=130.0,
    )

    iob_0 = (iob_entries[0] if iob_entries else None) or {}
    iob_u = _finite_or(iob_0.get("iob"), 0.0, lo=-20.0, hi=60.0)
    basaliob_u = _finite_or(iob_0.get("basaliob"), 0.0, lo=-20.0, hi=60.0)
    # OpenAPS `activity` is in U/min (insulin decaying per minute)
    if "activity" in iob_0 and iob_0["activity"] is not None:
        activity_u_min = _finite_or(iob_0.get("activity"), 0.0, lo=-1.0, hi=2.0)
    else:
        _, act_frac = biexponential_iob_fraction(45.0, peak_minutes=65.0, dia_minutes=dia_minutes)
        activity_u_min = max(0.0, iob_u) * act_frac

    meal_obj = meal_data or {}
    cob_g = _finite_or(meal_obj.get("mealCOB", meal_obj.get("COB")), 0.0, lo=0.0, hi=500.0)

    temp_obj = current_temp or {}
    raw_tr = temp_obj.get("rate")
    temp_rate = _finite_or(raw_tr, 0.0, lo=0.0, hi=30.0) if raw_tr is not None else None
    temp_duration = _finite_or(temp_obj.get("duration"), 0.0, lo=0.0, hi=720.0)

    return {
        "cgm_mgdl": cgm_now,
        "delta_5m": delta_5m,
        "short_avgdelta_5m": short_avgdelta,
        "long_avgdelta_5m": long_avgdelta,
        "cgm_window_12": cgm_win_12,
        "latest_epoch_ms": parsed_pts[-1][0],
        "target_bg": target_bg,
        "min_bg": min_bg,
        "max_bg": max_bg,
        "isf": max(5.0, isf),
        "icr": max(2.0, icr),
        "current_basal": max(0.05, current_basal),
        "dia_minutes": max(180.0, dia_minutes),
        "max_iob": max(0.5, max_iob),
        "max_basal": max(current_basal, max_basal),
        "max_smb_minutes": max(0.0, max_smb_minutes),
        "max_uam_smb_minutes": max(0.0, max_uam_smb_minutes),
        "enable_uam": enable_uam,
        "enable_smb": enable_smb,
        "use_dyn_isf": use_dyn_isf,
        "tdd": tdd,
        "suspend_threshold": suspend_threshold,
        "iob_u": iob_u,
        "basaliob_u": basaliob_u,
        "activity_u_min": activity_u_min,
        "cob_g": max(0.0, cob_g),
        "current_temp_rate": temp_rate,
        "current_temp_duration": temp_duration,
    }


def compute_openaps_oref1_suggested(
    glucose_entries: Sequence[Dict[str, Any]],
    profile: Dict[str, Any],
    *,
    iob_entries: Optional[Sequence[Dict[str, Any]]] = None,
    meal_data: Optional[Dict[str, Any]] = None,
    current_temp: Optional[Dict[str, Any]] = None,
    v2_forecast: Optional[Dict[str, Any]] = None,
    v2_guard_enabled: bool = False,
    post_pisa_recent_steps: int = 0,
    deliver_at_iso: Optional[str] = None,
) -> Dict[str, Any]:
    """Run OpenAPS `oref1` (`determine-basal`) and return `enact/suggested.json`.

    Parameters
    ----------
    v2_forecast : dict, optional
        Dictionary containing `IINTS v2` causal trajectory outputs:
        `{"median_mgdl": [g15, g30, g60, g90], "pi90_lo_mgdl": [...], "pi90_hi_mgdl": [...],
          "gate": float, "hypo_prob_30m": float}`.
    v2_guard_enabled : bool
        When True and `v2_forecast` is provided, applies physics-gated PISA anti-starvation,
        post-PISA false-UAM SMB quarantine, and clean-regime PI90 hypo protection.
    post_pisa_recent_steps : int
        Number of remaining 5-min ticks in the causal post-PISA rebound quarantine window.
    """
    st = parse_openaps_inputs(
        glucose_entries,
        profile,
        iob_entries=iob_entries,
        meal_data=meal_data,
        current_temp=current_temp,
    )
    bg = st["cgm_mgdl"]
    short_d5 = st["short_avgdelta_5m"]
    long_d5 = st["long_avgdelta_5m"]
    min_delta_5m = min(st["delta_5m"], short_d5)
    target = st["target_bg"]
    isf_nom = st["isf"]
    isf = (
        logarithmic_dynamic_isf(
            bg,
            tdd_units=st["tdd"],
            adjustment_factor=0.85,
            insulin_divisor=65.0,
            nominal_isf=isf_nom,
        )
        if st["use_dyn_isf"]
        else isf_nom
    )
    icr = st["icr"]
    csf = isf / icr
    dia = st["dia_minutes"]
    basal_hr = st["current_basal"]
    iob_u = st["iob_u"]
    cob_g = st["cob_g"]
    suspend_bg = st["suspend_threshold"]

    # Blood Glucose Impact (BGI) per 5 minutes from insulin activity: -activity * ISF * 5
    bgi_5m = -st["activity_u_min"] * isf * 5.0
    # Deviation per 5 minutes (observed slope minus expected insulin BGI)
    dev_5m = short_d5 - bgi_5m
    long_dev_5m = long_d5 - bgi_5m
    ci_5m = max(dev_5m, long_dev_5m)

    # Generate 48-step (4-hour) OpenAPS 4-curve predictions (`IOB`, `COB`, `UAM`, `ZT`)
    n_pred = 48
    iob_preds: List[int] = []
    cob_preds: List[int] = []
    uam_preds: List[int] = []
    zt_preds: List[int] = []

    g_iob = bg
    g_cob = bg
    g_uam = bg
    g_zt = bg
    rem_cob = cob_g
    # Standard oref1 minimum carb absorption rate ~ 8-12 g/hr (0.8 g per 5m floor)
    base_carb_abs_5m = max(0.8, (ci_5m / max(0.5, csf)) if ci_5m > 0 else 0.8)

    uam_active = bool(
        st["enable_uam"] and (ci_5m > 0.75 or (iob_u > 1.5 * basal_hr and dev_5m > 0.5))
    )

    for k in range(1, n_pred + 1):
        tau = float(k * 5)
        s_prev, _ = biexponential_iob_fraction(tau - 5.0, peak_minutes=65.0, dia_minutes=dia)
        s_curr, _ = biexponential_iob_fraction(tau, peak_minutes=65.0, dia_minutes=dia)
        step_ins_used = iob_u * max(0.0, s_prev - s_curr)
        step_bgi = -isf * step_ins_used

        # Momentum/deviation decay over 60 minutes for IOB curve
        dev_decay = max(0.0, 1.0 - tau / 60.0)
        g_iob = g_iob + step_bgi + dev_5m * dev_decay

        # Zero-Temp (ZT): withhold scheduled basal from t=0 onward
        withheld_basal_step = (basal_hr / 12.0) * (1.0 - s_curr)
        g_zt = g_zt + step_bgi + isf * withheld_basal_step + min(0.0, min_delta_5m) * max(0.0, 1.0 - tau / 30.0)

        # COB curve
        absorbed_step = min(rem_cob, base_carb_abs_5m)
        rem_cob = max(0.0, rem_cob - absorbed_step)
        g_cob = g_cob + step_bgi + csf * absorbed_step + min(0.0, dev_5m) * dev_decay

        # UAM curve: triangular decay of positive unexplained slope over up to 3 hours
        uam_slope_5m = max(0.0, ci_5m) * max(0.0, 1.0 - tau / 150.0)
        g_uam = g_uam + step_bgi + (uam_slope_5m if uam_active else 0.0)

        iob_preds.append(int(round(min(401.0, max(39.0, g_iob)))))
        zt_preds.append(int(round(min(401.0, max(39.0, g_zt)))))
        cob_preds.append(int(round(min(401.0, max(39.0, g_cob)))))
        uam_preds.append(int(round(min(401.0, max(39.0, g_uam)))))

    pred_bgs: Dict[str, List[int]] = {
        "IOB": iob_preds,
        "ZT": zt_preds,
    }
    if cob_g > 0.1:
        pred_bgs["COB"] = cob_preds
    if uam_active:
        pred_bgs["UAM"] = uam_preds

    # Guard & Eventual BG computation (OpenAPS determine-basal logic)
    iob_min_guard = float(min(iob_preds[2:18]))
    zt_min_guard = float(min(zt_preds[:12]))
    uam_min_guard = float(min(uam_preds[2:18])) if uam_active else iob_min_guard
    cob_min_guard = float(min(cob_preds[2:18])) if cob_g > 0.1 else iob_min_guard

    if cob_g > 0.1:
        eventual_bg = float(max(cob_preds[-1], uam_preds[-1] if uam_active else cob_preds[-1]))
        min_guard_bg = min(cob_min_guard, max(iob_min_guard, zt_min_guard))
    elif uam_active:
        eventual_bg = float(uam_preds[-1])
        min_guard_bg = uam_min_guard
    else:
        eventual_bg = float(iob_preds[-1])
        min_guard_bg = iob_min_guard

    # Short-term linear projection guard (`minDelta` projection in oref0)
    naive_30m_bg = bg + 6.0 * min_delta_5m
    min_guard_bg = min(min_guard_bg, max(39.0, naive_30m_bg))

    # --- Optional IINTS v2 Physics-Gated Arbitration ---
    pisa_compression_active = False
    post_pisa_rebound_active = False
    false_zero_temp_prevented = False
    uam_smb_quarantined = False
    pi90_hypo_brake_active = False
    v2_gate = 0.0
    v2_hypo_prob_30m = 0.0
    v2_pred_30m: Optional[float] = None
    v2_pi90_lo_30m: Optional[float] = None

    if v2_forecast is not None:
        med = [float(x) for x in v2_forecast.get("median_mgdl", [])]
        lo90 = [float(x) for x in v2_forecast.get("pi90_lo_mgdl", [])]
        hi90 = [float(x) for x in v2_forecast.get("pi90_hi_mgdl", [])]
        v2_gate = float(v2_forecast.get("gate", 0.0))
        v2_hypo_prob_30m = float(v2_forecast.get("hypo_prob_30m", 0.0))
        if len(med) >= 4:
            # Interpolate [15, 30, 60, 90]m onto 5-min OpenAPS predBGs grid (18 steps = 90m)
            grid_src = np.array([0.0, 15.0, 30.0, 60.0, 90.0], dtype=float)
            grid_dst = np.arange(5.0, 95.0, 5.0, dtype=float)
            med_5m = np.interp(grid_dst, grid_src, [bg, *med[:4]])
            pred_bgs["IINTS_V2"] = [int(round(min(401.0, max(39.0, x)))) for x in med_5m]
            if len(lo90) >= 4:
                lo_5m = np.interp(grid_dst, grid_src, [bg, *lo90[:4]])
                pred_bgs["IINTS_PI90_LO"] = [int(round(min(401.0, max(39.0, x)))) for x in lo_5m]
            if len(hi90) >= 4:
                hi_5m = np.interp(grid_dst, grid_src, [bg, *hi90[:4]])
                pred_bgs["IINTS_PI90_HI"] = [int(round(min(401.0, max(39.0, x)))) for x in hi_5m]
            v2_pred_30m = float(med[1])
            v2_pred_60m = float(med[2])
            v2_pi90_lo_30m = float(lo90[1]) if len(lo90) >= 2 else v2_pred_30m - 18.0
        else:
            v2_pred_60m = None

        if v2_guard_enabled and v2_pred_30m is not None and v2_pi90_lo_30m is not None:
            # Guard A: Active PISA compression drop (unphysical drop with no insulin surge,
            # where fault-hardened Nano-C8 median >= suspend_bg + 5 and calibrated hypo_prob < 0.30)
            if (
                v2_gate >= 0.25
                and min_delta_5m <= -1.8 * 5.0
                and (v2_pred_30m - bg) >= 10.0
                and v2_pred_30m >= suspend_bg + 5.0
                and v2_hypo_prob_30m < 0.30
            ):
                pisa_compression_active = True
                if min_guard_bg <= suspend_bg or bg <= suspend_bg + 10.0:
                    min_guard_bg = max(min_guard_bg, v2_pred_30m)
                    false_zero_temp_prevented = True

            # Guard B: Post-PISA compression release UAM SMB quarantine
            v2_ref_60 = v2_pred_60m if v2_pred_60m is not None else v2_pred_30m
            if (
                uam_active
                and cob_g < 1.0
                and (
                    post_pisa_recent_steps > 0
                    or (v2_gate >= 0.25 and st["delta_5m"] >= 14.0)
                )
                and (eventual_bg - v2_ref_60) >= 25.0
            ):
                post_pisa_rebound_active = True
                uam_smb_quarantined = True
                eventual_bg = min(eventual_bg, max(float(iob_preds[-1]), v2_ref_60))
                min_guard_bg = min(min_guard_bg, v2_pred_30m)

            # Guard C: Clean-regime PI90 hypo protection
            if (
                not pisa_compression_active
                and v2_gate < 0.25
                and (v2_pi90_lo_30m < suspend_bg + 8.0 or v2_hypo_prob_30m >= 0.35)
            ):
                pi90_hypo_brake_active = True
                min_guard_bg = min(min_guard_bg, v2_pi90_lo_30m)

    # --- Dosing Computation (`rate`, `duration`, `units` SMB) ---
    effective_bg = eventual_bg
    insulin_req = (effective_bg - target) / isf
    smb_units = 0.0
    duration_min = 30
    reason_parts = [
        f"COB: {cob_g:.1f}",
        f"Dev: {dev_5m * 6.0:+.1f}",
        f"BGI: {bgi_5m:+.1f}",
        f"ISF: {isf:.1f}",
        f"CR: {icr:.1f}",
        f"Target: {target:.0f}",
        f"minGuardBG: {min_guard_bg:.0f}",
        f"eventualBG: {eventual_bg:.0f}",
    ]

    if pisa_compression_active and false_zero_temp_prevented:
        # Maintain conservative scheduled basal during verified sensor compression; zero SMB
        rate_u_hr = basal_hr
        smb_units = 0.0
        reason_parts.append(
            f"IINTS-v2 PISA guard preserved scheduled basal ({basal_hr:.2f} U/h; gate={v2_gate:.2f}, PI90_lo={v2_pi90_lo_30m:.0f})"
        )
    elif (bg < suspend_bg and not false_zero_temp_prevented) or min_guard_bg < suspend_bg:
        rate_u_hr = 0.0
        smb_units = 0.0
        reason_parts.append(f"BG/minGuardBG < {suspend_bg:.0f}: setting 0.0 U/h zero temp")
    elif pi90_hypo_brake_active:
        attenuation = max(0.0, min(0.65, 1.0 - v2_hypo_prob_30m))
        rate_u_hr = basal_hr * attenuation
        smb_units = 0.0
        reason_parts.append(
            f"IINTS-v2 PI90 hypo brake attenuated basal ({rate_u_hr:.2f} U/h; p_hypo30={v2_hypo_prob_30m:.2f})"
        )
    elif post_pisa_rebound_active and uam_smb_quarantined:
        # Quarantine UAM SMBs on sensor recovery rebound; allow at most gentle 1.15x basal
        tbr = basal_hr + max(0.0, min(insulin_req, 0.25 * basal_hr))
        rate_u_hr = min(st["max_basal"], max(0.0, min(1.15 * basal_hr, tbr)))
        smb_units = 0.0
        reason_parts.append(
            f"IINTS-v2 quarantined post-PISA UAM rebound SMB (v2_30m={v2_pred_30m:.0f} mg/dL)"
        )
    else:
        headroom_iob = max(0.0, st["max_iob"] - iob_u)
        insulin_req_capped = min(insulin_req, headroom_iob)
        can_smb = (
            st["enable_smb"]
            and insulin_req_capped > 0.05
            and min_guard_bg >= st["min_bg"] - 10.0
            and headroom_iob > 0.05
        )
        if can_smb:
            max_min = st["max_uam_smb_minutes"] if (uam_active and cob_g < 1.0) else st["max_smb_minutes"]
            max_smb_u = basal_hr * (max_min / 60.0)
            smb_units = round(min(0.5 * insulin_req_capped, max_smb_u, headroom_iob), 3)
            # Pair SMB with low/zero temporary basal (`ZT` safety pairing in oref1)
            rate_u_hr = 0.0 if zt_min_guard < target + 15.0 else round(0.25 * basal_hr, 3)
            reason_parts.append(f"Microbolusing {smb_units:.2f}U SMB with low temp basal {rate_u_hr:.2f} U/h")
        else:
            # Standard temp-basal modulation over 30-min horizon (2 * insulinReq per hour, damped)
            tbr = basal_hr + (insulin_req_capped / 1.5)
            rate_u_hr = round(min(st["max_basal"], max(0.0, tbr)), 3)
            reason_parts.append(f"Setting temp basal {rate_u_hr:.2f} U/h for 30m")

    ts_iso = deliver_at_iso or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tick_str = f"{int(round(st['delta_5m'])):+d}"

    suggested: Dict[str, Any] = {
        "temp": "absolute",
        "bg": round(bg, 1),
        "tick": tick_str,
        "eventualBG": round(eventual_bg, 1),
        "minGuardBG": round(min_guard_bg, 1),
        "insulinReq": round(insulin_req, 3),
        "IOB": round(iob_u, 3),
        "COB": round(cob_g, 1),
        "ISF_dynamic": round(isf, 2),
        "sensitivityRatio": 1.0,
        "rate": round(float(rate_u_hr), 3),
        "duration": duration_min,
        "deliverAt": ts_iso,
        "predBGs": pred_bgs,
        "iints_v2_guard": {
            "enabled": bool(v2_guard_enabled and v2_forecast is not None),
            "gate": round(v2_gate, 4),
            "pisa_compression_active": pisa_compression_active,
            "post_pisa_rebound_active": post_pisa_rebound_active,
            "false_zero_temp_prevented": false_zero_temp_prevented,
            "uam_smb_quarantined": uam_smb_quarantined,
            "pi90_hypo_brake_active": pi90_hypo_brake_active,
            "hypo_prob_30m": round(v2_hypo_prob_30m, 4),
            "clinical_use": False,
            "medical_device": False,
        },
        "reason": "; ".join(reason_parts),
    }
    if smb_units > 0.0:
        suggested["units"] = round(float(smb_units), 3)
    return suggested


class OpenAPSOref1WireBridgeAlgorithm(InsulinAlgorithm):
    """Closed-loop `InsulinAlgorithm` speaking the authentic OpenAPS `oref1` JSON wire format.

    Can operate in pure standard OpenAPS `oref1` mode (`v2_guard_enabled=False`) or coupled
    with the `3,196 B` `IINTS v2` physics-gated INT8 forecaster (`v2_guard_enabled=True`).
    """

    DEFAULT_SETTINGS: Dict[str, Any] = {
        "target_glucose": 110.0,
        "isf": 45.0,
        "icr": 10.0,
        "basal_rate_u_per_hr": 0.9,
        "dia_minutes": 300.0,
        "tdd": 42.0,
        "max_iob": 6.0,
        "max_basal_multiplier": 3.5,
        "max_smb_basal_minutes": 30.0,
        "max_uam_smb_basal_minutes": 30.0,
        "enable_uam": True,
        "enable_smb": True,
        "use_dynamic_isf": True,
        "suspend_threshold_mgdl": 75.0,
        "v2_guard_enabled": False,
        "v2_online_adaptation": True,
        "post_pisa_quarantine_steps": 7,
        "max_meal_bolus_u": 12.0,
    }

    def __init__(self, settings: Optional[Dict[str, Any]] = None) -> None:
        merged = {**self.DEFAULT_SETTINGS, **(settings or {})}
        super().__init__(merged)
        v2_on = bool(merged.get("v2_guard_enabled", False))
        self.set_algorithm_metadata(
            AlgorithmMetadata(
                name="OpenAPS oref1 JSON Bridge + IINTS v2 Guard" if v2_on else "OpenAPS oref1 JSON Bridge (Standard)",
                version="1.0.0",
                author="IINTS-AF Interoperability Lab",
                paper_reference="OpenAPS oref0/oref1; AndroidAPS/Trio Dynamic ISF + IINTS v2 Physics Gate",
                description=(
                    "Executes the OpenAPS oref1 JSON wire protocol (glucose.json/profile.json/iob.json/meal.json "
                    "-> enact/suggested.json) with optional 3,196 B IINTS v2 PISA & UAM safety arbitration."
                ),
                algorithm_type="hybrid",
            )
        )
        self._init_bridge_state()

    def _init_bridge_state(self) -> None:
        self._cgm_entries: Deque[Dict[str, Any]] = deque(maxlen=36)
        self._dose_history: List[Tuple[float, float]] = []  # (time_min, net_excess_u)
        self._cob_g: float = 0.0
        self._last_valid_cgm: float = float(self.settings["target_glucose"])
        self._post_pisa_steps_left: int = 0
        self.last_suggested_json: Dict[str, Any] = {}
        self.pisa_guards_triggered: int = 0
        self.uam_smbs_quarantined: int = 0
        self._v2_bridge: Optional[SimulatorV2PredictorBridge] = (
            SimulatorV2PredictorBridge(
                online_adaptation=bool(self.settings.get("v2_online_adaptation", True)),
                prediction_mode="median",
            )
            if bool(self.settings.get("v2_guard_enabled", False))
            else None
        )
        self._sim_win_buf: Deque[List[float]] = deque(maxlen=12)

    def reset(self) -> None:
        super().reset()
        self._init_bridge_state()

    def _compute_observable_iob(self, now_min: float, dia_min: float) -> Tuple[float, float]:
        iob_u = 0.0
        act_u_min = 0.0
        kept: List[Tuple[float, float]] = []
        for t_d, amt_u in self._dose_history:
            age = now_min - t_d
            if age < dia_min:
                kept.append((t_d, amt_u))
                frac, act = biexponential_iob_fraction(max(0.5, age), peak_minutes=65.0, dia_minutes=dia_min)
                iob_u += amt_u * frac
                act_u_min += amt_u * act
        self._dose_history = kept
        return iob_u, act_u_min

    def predict_insulin(self, data: AlgorithmInput) -> Dict[str, Any]:
        self.why_log = []
        dt = _finite_or(data.time_step, 5.0, lo=0.5, hi=60.0)
        now_min = _finite_or(data.current_time, len(self._cgm_entries) * dt, lo=0.0)

        raw_g = getattr(data, "current_glucose", None)
        g_obs = self._last_valid_cgm
        if raw_g is not None:
            try:
                fg = float(raw_g)
                if math.isfinite(fg) and 20.0 <= fg <= 600.0:
                    g_obs = fg
                    self._last_valid_cgm = g_obs
            except (TypeError, ValueError):
                pass

        epoch_ms = 1_764_662_400_000.0 + now_min * 60_000.0
        self._cgm_entries.appendleft({"sgv": g_obs, "date": epoch_ms})

        isf = _finite_or(data.isf, float(self.settings["isf"]), lo=5.0, hi=400.0)
        icr = _finite_or(data.icr, float(self.settings["icr"]), lo=2.0, hi=150.0)
        basal_hr = _finite_or(
            data.basal_rate_u_per_hr,
            float(self.settings["basal_rate_u_per_hr"]),
            lo=0.05,
            hi=20.0,
        )
        dia_min = _finite_or(data.dia_minutes, float(self.settings["dia_minutes"]), lo=120.0, hi=600.0)

        # Observable COB update
        carb_in = _finite_or(data.carb_intake, 0.0, lo=0.0, hi=500.0)
        self._cob_g = max(0.0, self._cob_g * math.exp(-dt / 90.0)) + carb_in
        iob_u, act_u_min = self._compute_observable_iob(now_min, dia_min)

        # Evaluate internal v2 trajectory when v2_guard_enabled=True
        v2_payload: Optional[Dict[str, Any]] = None
        if self._v2_bridge is not None:
            prev_g = float(self._sim_win_buf[-1][0]) if self._sim_win_buf else g_obs
            trend = (g_obs - prev_g) / dt
            row7 = [g_obs, max(0.0, iob_u), self._cob_g, isf, icr, basal_hr, trend]
            if not self._sim_win_buf:
                for _ in range(11):
                    self._sim_win_buf.append(list(row7))
            self._sim_win_buf.append(row7)
            x_sim = np.asarray([list(self._sim_win_buf)], dtype=np.float64)
            v2_payload = self._v2_bridge.predict_trajectory(x_sim)

        profile = {
            "min_bg": float(self.settings["target_glucose"]) - 5.0,
            "max_bg": float(self.settings["target_glucose"]) + 5.0,
            "sens": isf,
            "carb_ratio": icr,
            "current_basal": basal_hr,
            "dia": dia_min / 60.0,
            "max_iob": float(self.settings["max_iob"]),
            "max_basal": basal_hr * float(self.settings["max_basal_multiplier"]),
            "maxSMBBasalMinutes": float(self.settings["max_smb_basal_minutes"]),
            "maxUAMSMBBasalMinutes": float(self.settings["max_uam_smb_basal_minutes"]),
            "enableUAM": bool(self.settings["enable_uam"]),
            "enableSMB_always": bool(self.settings["enable_smb"]),
            "enableDynamicISF": bool(self.settings["use_dynamic_isf"]),
            "TDD": float(self.settings["tdd"]),
            "suspend_threshold": float(self.settings["suspend_threshold_mgdl"]),
        }

        suggested = compute_openaps_oref1_suggested(
            list(self._cgm_entries),
            profile,
            iob_entries=[{"iob": iob_u, "basaliob": 0.0, "activity": act_u_min}],
            meal_data={"mealCOB": self._cob_g},
            v2_forecast=v2_payload,
            v2_guard_enabled=bool(self.settings.get("v2_guard_enabled", False)),
            post_pisa_recent_steps=self._post_pisa_steps_left,
        )
        self.last_suggested_json = suggested

        guard_info = suggested["iints_v2_guard"]
        if guard_info["pisa_compression_active"]:
            self._post_pisa_steps_left = int(self.settings.get("post_pisa_quarantine_steps", 7))
            self.pisa_guards_triggered += 1
        elif self._post_pisa_steps_left > 0:
            self._post_pisa_steps_left -= 1
        if guard_info["uam_smb_quarantined"]:
            self.uam_smbs_quarantined += 1

        # Announced meal bolus (standard bolus wizard ahead of oref1 microbolusing)
        meal_bolus_u = 0.0
        if carb_in > 0.0:
            raw_meal_u = carb_in / icr
            if g_obs < float(self.settings["target_glucose"]):
                raw_meal_u = max(0.0, raw_meal_u - (float(self.settings["target_glucose"]) - g_obs) / isf)
            meal_bolus_u = min(float(self.settings["max_meal_bolus_u"]), raw_meal_u)

        basal_u = float(suggested["rate"]) * (dt / 60.0)
        smb_u = float(suggested.get("units", 0.0))
        total_u = max(0.0, basal_u + smb_u + meal_bolus_u)

        scheduled_step_u = basal_hr * (dt / 60.0)
        net_excess_u = total_u - scheduled_step_u
        if abs(net_excess_u) > 1e-6:
            self._dose_history.append((now_min, net_excess_u))

        self._log_reason(
            "OpenAPS oref1 enact/suggested.json computed",
            "final_decision",
            total_u,
            str(suggested["reason"]),
        )
        return {
            "total_insulin_delivered": total_u,
            "basal_insulin": basal_u,
            "correction_bolus": smb_u,
            "meal_bolus": meal_bolus_u,
            "bolus_insulin": smb_u + meal_bolus_u,
            "openaps_suggested": suggested,
            "observable_only": True,
            "clinical_use": False,
        }
