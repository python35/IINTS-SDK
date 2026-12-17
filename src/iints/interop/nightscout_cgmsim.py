"""Nightscout & `CGMSim` v1–v3 Bidirectional JSON Payload Adapter (Zero-Dependency).

Converts standard Nightscout / `CGMSim` REST/JSON documents (`entries.json`,
`treatments.json`, `profile.json`) to and from:
1. Standardized 5-minute `IINTS` clinical DataFrames (`timestamp`, `glucose`, `bolus`,
   `basal`, `carbs`), and
2. OpenAPS `oref0`/`oref1` wire inputs (`glucose.json`, `meal.json`, `iob.json`).

Safety Boundary: `CLINICAL_USE = False`, `MEDICAL_DEVICE = False`. Research & emulation only.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from iints.core.algorithms.whitebox_aid_pump import biexponential_iob_fraction

__all__ = [
    "CLINICAL_USE",
    "MEDICAL_DEVICE",
    "nightscout_to_dataframe",
    "dataframe_to_nightscout_bundle",
    "nightscout_to_openaps_inputs",
]

CLINICAL_USE: bool = False
MEDICAL_DEVICE: bool = False


def _parse_ts(raw: Any) -> Optional[pd.Timestamp]:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
        val = float(raw)
        unit_lit: Any = "ms" if val > 1e11 else "s"
        ts_num = pd.to_datetime(val, unit=unit_lit, utc=True, errors="coerce")
        return None if pd.isna(ts_num) else pd.Timestamp(ts_num)
    ts = pd.to_datetime(raw, utc=True, errors="coerce")
    return None if pd.isna(ts) else ts


def _finite_pos_or_zero(raw: Any) -> float:
    if raw is None:
        return 0.0
    try:
        v = float(raw)
        return v if (math.isfinite(v) and v > 0.0) else 0.0
    except (TypeError, ValueError):
        return 0.0


def nightscout_to_dataframe(
    entries: Iterable[Dict[str, Any]],
    treatments: Optional[Iterable[Dict[str, Any]]] = None,
    *,
    default_basal_u_hr: float = 0.85,
) -> pd.DataFrame:
    """Convert Nightscout / `CGMSim` `entries.json` + `treatments.json` into a 5-min DataFrame."""
    cgm_rows: List[Dict[str, Any]] = []
    ts_only_bounds: List[pd.Timestamp] = []
    for item in entries:
        sgv = item.get("sgv", item.get("glucose", item.get("mbg")))
        raw_ts = item.get("date") if item.get("date") is not None else (item.get("dateString") or item.get("created_at"))
        ts = _parse_ts(raw_ts)
        if ts is None:
            continue
        floored_ts = ts.floor("5min")
        if sgv is None:
            ts_only_bounds.append(floored_ts)
            continue
        try:
            f_sgv = float(sgv)
        except (TypeError, ValueError):
            ts_only_bounds.append(floored_ts)
            continue
        # Mask non-finite readings and Dexcom/Nightscout transmitter error codes (< 20 or > 600 mg/dL, e.g. 5=?SN, 10=???)
        if not math.isfinite(f_sgv) or f_sgv < 20.0 or f_sgv > 600.0:
            ts_only_bounds.append(floored_ts)
            continue
        cgm_rows.append({"timestamp": floored_ts, "glucose": f_sgv})

    if not cgm_rows:
        raise ValueError("No valid Nightscout/CGMSim entries in [20, 600] mg/dL found")

    cgm_grouped: pd.DataFrame = pd.DataFrame(cgm_rows).groupby("timestamp", as_index=False)["glucose"].mean()  # type: ignore[assignment]
    cgm_df = cgm_grouped.sort_values(by="timestamp").reset_index(drop=True)
    all_ts = list(cgm_df["timestamp"]) + ts_only_bounds
    t_min = min(all_ts)
    t_max = max(all_ts)
    grid = pd.date_range(t_min, t_max, freq="5min", tz="UTC")
    df = pd.DataFrame({"timestamp": grid}).merge(cgm_df, on="timestamp", how="left")
    df["bolus"] = 0.0
    df["carbs"] = 0.0
    base_b = float(default_basal_u_hr) if math.isfinite(float(default_basal_u_hr)) and float(default_basal_u_hr) >= 0.0 else 0.85
    df["basal"] = base_b

    for tr in treatments or []:
        raw_tr_ts = tr.get("created_at") or tr.get("timestamp") or (tr.get("date") if tr.get("date") is not None else None)
        ts = _parse_ts(raw_tr_ts)
        if ts is None:
            continue
        b_ts = ts.floor("5min")
        mask = df["timestamp"] == b_ts
        ins_u = _finite_pos_or_zero(tr.get("insulin"))
        if ins_u > 0.0 and mask.any():
            df.loc[mask, "bolus"] += ins_u
        carbs_g = _finite_pos_or_zero(tr.get("carbs"))
        if carbs_g > 0.0 and mask.any():
            df.loc[mask, "carbs"] += carbs_g
        ev_type = str(tr.get("eventType", "")).lower()
        if "temp basal" in ev_type and (tr.get("rate") is not None or tr.get("absolute") is not None):
            raw_rate = tr.get("absolute") if tr.get("absolute") is not None else tr.get("rate", base_b)
            if raw_rate is None:
                continue
            try:
                rate = float(raw_rate)
                dur = float(tr.get("duration", 30.0))
            except (TypeError, ValueError):
                continue
            if math.isfinite(rate) and rate >= 0.0 and math.isfinite(dur):
                end_ts = b_ts + pd.Timedelta(minutes=max(5.0, dur))
                t_mask = (df["timestamp"] >= b_ts) & (df["timestamp"] < end_ts)
                df.loc[t_mask, "basal"] = rate

    df["time_minutes"] = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds() / 60.0
    return df


def dataframe_to_nightscout_bundle(
    df: pd.DataFrame,
    *,
    device: str = "iints-cgmsim-bridge",
) -> Dict[str, Any]:
    """Export an `IINTS` simulation or clinical DataFrame to Nightscout/`CGMSim` JSON."""
    entries: List[Dict[str, Any]] = []
    treatments: List[Dict[str, Any]] = []
    df_clean = df.reset_index(drop=True)

    if "timestamp" in df_clean.columns:
        ts_series: pd.Series = pd.Series(pd.to_datetime(df_clean["timestamp"], utc=True))
    else:
        base = pd.Timestamp("2026-12-01T08:00:00Z")
        mins = df_clean["time_minutes"] if "time_minutes" in df_clean.columns else np.arange(len(df_clean)) * 5.0
        ts_series = pd.Series(base + pd.to_timedelta(mins, unit="m"))

    g_col = (
        "cgm_glucose"
        if "cgm_glucose" in df_clean.columns
        else ("glucose" if "glucose" in df_clean.columns else "glucose_actual_mgdl")
    )
    prev_g: Optional[float] = None
    for pos, row in enumerate(df_clean.to_dict("records")):
        ts: pd.Timestamp = ts_series.iloc[pos]
        if pd.isna(ts):
            continue
        epoch_ms = int(round(ts.timestamp() * 1000.0))
        iso_s = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
        g_val = row.get(g_col)
        if g_val is not None and pd.notna(g_val):
            try:
                fg = float(g_val)
            except (TypeError, ValueError):
                fg = float("nan")
            if math.isfinite(fg) and 20.0 <= fg <= 600.0:
                delta = 0.0 if prev_g is None else (fg - prev_g)
                direction = (
                    "DoubleUp" if delta >= 15 else
                    "SingleUp" if delta >= 10 else
                    "FortyFiveUp" if delta >= 5 else
                    "DoubleDown" if delta <= -15 else
                    "SingleDown" if delta <= -10 else
                    "FortyFiveDown" if delta <= -5 else
                    "Flat"
                )
                entries.append(
                    {
                        "type": "sgv",
                        "sgv": int(round(fg)),
                        "date": epoch_ms,
                        "dateString": iso_s,
                        "direction": direction,
                        "device": device,
                    }
                )
                prev_g = fg

        raw_bolus = row["bolus"] if "bolus" in row else row.get("bolus_insulin", 0.0)
        raw_carbs = row["carbs"] if "carbs" in row else row.get("carb_intake", 0.0)
        bolus = _finite_pos_or_zero(raw_bolus)
        carbs = _finite_pos_or_zero(raw_carbs)
        if bolus > 0.0 or carbs > 0.0:
            treatments.append(
                {
                    "eventType": "Meal Bolus" if carbs > 0.0 else "Correction Bolus",
                    "created_at": iso_s,
                    "insulin": round(bolus, 3) if bolus > 0.0 else None,
                    "carbs": round(carbs, 1) if carbs > 0.0 else None,
                    "enteredBy": device,
                }
            )

    # Nightscout convention: newest first in entries.json
    entries.reverse()
    return {
        "entries": entries,
        "treatments": treatments,
        "clinical_use": False,
        "medical_device": False,
    }


def nightscout_to_openaps_inputs(
    entries: Sequence[Dict[str, Any]],
    treatments: Optional[Sequence[Dict[str, Any]]],
    profile: Dict[str, Any],
) -> Dict[str, Any]:
    """Convert Nightscout/`CGMSim` payloads directly into OpenAPS `oref1` inputs."""
    df = nightscout_to_dataframe(
        entries,
        treatments,
        default_basal_u_hr=float(profile.get("current_basal", 0.85)),
    )
    now_ts = df["timestamp"].iloc[-1]
    dia_min = float(profile.get("dia", 5.0)) * 60.0
    iob_u = 0.0
    act_u_min = 0.0
    cob_g = 0.0
    sched_basal = float(profile.get("current_basal", 0.85))
    for _, row in df.iterrows():
        age_min = float((now_ts - row["timestamp"]).total_seconds() / 60.0)
        net_u = float(row["bolus"]) + (float(row["basal"]) - sched_basal) * (5.0 / 60.0)
        if 0.0 <= age_min < dia_min and abs(net_u) > 1e-6:
            frac, act = biexponential_iob_fraction(max(0.5, age_min), peak_minutes=65.0, dia_minutes=dia_min)
            iob_u += net_u * frac
            act_u_min += net_u * act
        if 0.0 <= age_min < 240.0 and float(row["carbs"]) > 0.0:
            cob_g += float(row["carbs"]) * max(0.0, 1.0 - age_min / 180.0)

    return {
        "glucose_entries": list(entries),
        "profile": dict(profile),
        "iob_entries": [{"iob": round(iob_u, 4), "basaliob": 0.0, "activity": round(act_u_min, 6)}],
        "meal_data": {"mealCOB": round(cob_g, 2)},
    }
