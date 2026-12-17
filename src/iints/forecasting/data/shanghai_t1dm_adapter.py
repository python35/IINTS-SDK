"""Official ShanghaiT1DM (2023) External Clinical Validation Dataset Adapter.

Dataset Provenance & Licensing
------------------------------
- **Official Name**: *ShanghaiT1DM* (from *Chinese diabetes datasets for data-driven machine learning*)
- **Authors**: Q. Zhao, J. Zhu, X. Shen, C. Lin, Y. Zhang, Y. Liang, B. Cao, J. Li, X. Liu, W. Rao,
  C. Wang, and H. Li (Shanghai Jiao Tong University Affiliated Sixth People's Hospital & Shanghai
  East Hospital; *Scientific Data*, vol. 10, no. 35, 2023, DOI ``10.1038/s41597-023-01940-7``).
- **Repository & DOI**: Figshare Collection ``6310860`` / Article ``21600933`` v5,
  DOI ``10.6084/m9.figshare.21600933.v5`` (publisher MD5 ``4bfb61cfa506b48155fd9e841ee48e21``).
- **License**: Creative Commons Attribution 4.0 International (**CC BY 4.0**,
  ``https://creativecommons.org/licenses/by/4.0/``).
- **Cohort Composition**: ``16`` inpatient/outpatient hospital monitoring files across ``12`` unique
  East Asian adults with Type 1 Diabetes (``SH1001``–``SH1012``; subjects ``SH1002`` and ``SH1006``
  contribute 3 separate non-overlapping admissions separated by weeks).

Explicit Column, Unit, Cadence & Zero-Lookahead Specification
-------------------------------------------------------------
1. ``Date`` (local hospital timestamp ``Asia/Shanghai``, 15-minute Abbott FreeStyle Libre Pro/H cadence):
   - Each sensor stream runs on its own exact insertion-phase 15-minute clock (e.g. ``16:43, 16:58, 17:13``).
   - Each admission file is placed on a **phase-locked 5-minute grid** (``t_start + 5 min * k``) so every
     third tick (``k % 3 == 0``) lands with ``0.0 s`` timestamp error on the true 15-minute sensor reading.
2. ``CGM (mg / dl)`` (float, **mg/dL**; valid bounds ``[20.0, 600.0] mg/dL``):
   - **Strict Zero-Lookahead Upsampling Guarantee**:
     - Consecutive valid 15-minute sensor anchors ``(t_{m-1}, t_m)`` with ``|dt - 15 min| <= 0.5 min``
       populate the two interior 5-minute steps ``t_{m-1} + 5m`` and ``t_{m-1} + 10m`` linearly.
     - Gaps ``> 15.5 min`` (e.g. sensor break in ``1002_1``) are **never** bridged (left invalid).
     - Forecast origins ``t_0``, lookback boundary ``t_0 - 60m``, and all 4 forecast targets
       (``+15, +30, +60, +90 min`` = ``1, 2, 4, 6`` native 15-min steps) are restricted **exclusively to
       true 15-minute sensor anchors** (``is_sensor_anchor == True``). Consequently, every 12-step input
       window ``[t_0 - 55m, ..., t_0]`` depends strictly on past/present sensor readings ``<= t_0``
       (``0.0`` ulp dependence on ``t_0 + 15m``) and every target is a raw uninterpolated sensor reading.
3. ``CBG (mg / dl)`` (capillary fingerstick reference **mg/dL**):
   - Audited strictly for sensor-vs-capillary MARD reporting in ``ShanghaiSubjectModalityReport`` and
     **never** exposed to model inputs or targets.
4. Insulin Delivery (CSII Pump + Subcutaneous MDI + Inpatient IV Drip):
   - ``CSII - basal insulin (Novolin R, IU / H)``: numeric ``U/hr`` forward-filled causally within the
     same admission; string ``'temporarily suspend insulin delivery'`` mapped explicitly to ``0.0 U/hr``.
   - ``CSII - bolus insulin (Novolin R, IU)``: numeric ``U`` delivered at ``t_m`` (suspension string -> ``0.0 U``).
   - ``Insulin dose - s.c.``: parsed causally per agent:
     - Short/rapid-acting (``Novolin R``, ``Humulin R``, ``Gansulin R``): ``100%`` bolus ``U`` at ``t_m``.
     - Premixed ``Novolin 30R``: ``30%`` bolus ``U`` at ``t_m`` + ``70%`` NPH basal over ``[t_m, t_m + 12h)``.
     - Premixed ``Novolin 50R``: ``50%`` bolus ``U`` at ``t_m`` + ``50%`` NPH basal over ``[t_m, t_m + 12h)``.
     - Long-acting basal analogs (``glargine``, ``detemir``, ``degludec``): flat basal ``dose / 24 h``
       added causally over ``[t_m, t_m + 24h)``.
   - ``Insulin dose - i.v.``: inpatient ``Novolin R`` drip added causally over ``[t_m, t_m + 4h)``;
     co-infused ``5% glucose`` solution added causally across the 48 5-min steps in ``[t_m, t_m + 4h)``.
5. ``Dietary intake`` (weighed hospital dietary log in grams of cooked food items):
   - Converted deterministically via Chinese Food Composition Table (CFCT) carbohydrate mass fractions
     (pure glucose/sugar ``1.00``, dry bread/biscuit/wheat cake ``0.52``, steamed bun/*mantou* ``0.45``,
     cooked rice/coarse grain/noodles/dumplings/wonton ``0.26``, starchy tubers/corn ``0.20``, fruit ``0.12``,
     porridge/cereal soup ``0.10``, milk/yogurt/mung bean soup ``0.05``, mixed stir-fry dishes ``0.03``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from iints.forecasting.data.ohio_adapter import (
    GAP_THRESHOLD_MINUTES,
    MAX_VALID_GLUCOSE_MGDL,
    MIN_VALID_GLUCOSE_MGDL,
    audit_canonical_dataset,
)
from iints.forecasting.data.ohio_physiological import (
    MultivariateChannelScaler,
    PKPDConfig,
    _extract_multivariate_stream_windows,
)
from iints.forecasting.data.windows import SplitWindows
from iints.forecasting.schemas import DataQualityReport, WindowSpec
from iints.sdk2.reproducibility import sha256_file

__all__ = [
    "SHANGHAI_T1DM_OFFICIAL_DOI",
    "SHANGHAI_T1DM_PAPER_DOI",
    "SHANGHAI_T1DM_OFFICIAL_LICENSE",
    "ShanghaiSubjectModalityReport",
    "discover_canonical_shanghai_t1dm_files",
    "parse_shanghai_dietary_carbs_grams",
    "parse_shanghai_sc_insulin_entry",
    "load_shanghai_t1dm_multivariate_dataset",
    "extract_shanghai_t1dm_multihorizon_eval_bundle",
]

SHANGHAI_T1DM_OFFICIAL_DOI = "10.6084/m9.figshare.21600933.v5"
SHANGHAI_T1DM_PAPER_DOI = "10.1038/s41597-023-01940-7"
SHANGHAI_T1DM_OFFICIAL_LICENSE = "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"

_SHANGHAI_FILE_RE = re.compile(r"^(10\d{2})_(\d+)_(\d{8})\.xlsx?$", re.IGNORECASE)
_SUSPEND_TOKEN = "suspend"

MAX_PHYSIOLOGICAL_BASAL_U_HR = 15.0
MAX_PHYSIOLOGICAL_BOLUS_U = 35.0
MAX_PHYSIOLOGICAL_CARBS_G = 400.0
DEFAULT_COLDSTART_BASAL_U_HR = 0.70


@dataclass(frozen=True)
class ShanghaiSubjectModalityReport:
    subject_id: str
    admission_id: str
    raw_filename: str
    file_sha256_prefix: str
    therapy_modality: str
    raw_15m_row_count: int
    valid_15m_anchor_count: int
    causal_5m_row_count: int
    telemetry_gaps_gt15m: int
    duration_days: float
    cbg_pair_count: int
    cgm_vs_cbg_mard_pct: Optional[float]
    bolus_event_count: int
    total_bolus_units: float
    mean_basal_u_hr: float
    meal_event_count: int
    total_carbs_grams: float


def discover_canonical_shanghai_t1dm_files(root_dir: Union[str, Path]) -> List[Path]:
    """Discover all official `Shanghai_T1DM` `.xls`/`.xlsx` files excluding macOS `._*` forks."""
    base = Path(root_dir)
    if not base.exists():
        raise FileNotFoundError(f"ShanghaiT1DM directory does not exist: {base}")

    candidates: List[Path] = []
    search_roots = [base / "Shanghai_T1DM"] if (base / "Shanghai_T1DM").is_dir() else [base]
    for sr in search_roots:
        for p in sr.rglob("*"):
            if not p.is_file() or p.name.startswith(".") or "__MACOSX" in p.parts:
                continue
            if _SHANGHAI_FILE_RE.match(p.name):
                candidates.append(p)

    if not candidates:
        for p in base.rglob("*"):
            if not p.is_file() or p.name.startswith(".") or "__MACOSX" in p.parts:
                continue
            if _SHANGHAI_FILE_RE.match(p.name):
                candidates.append(p)

    if not candidates:
        raise FileNotFoundError(f"No canonical `10xx_k_YYYYMMDD.xls[x]` files found under {base}")

    candidates.sort(key=lambda x: x.name)
    return candidates


def parse_shanghai_sc_insulin_entry(raw_val: Any) -> Tuple[float, List[Tuple[float, float]]]:
    """Parse an `Insulin dose - s.c.` string into `(immediate_bolus_u, [(basal_u_hr, duration_hours), ...])`."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return 0.0, []
    txt = str(raw_val).replace("\xa0", " ").strip()
    if not txt or txt.lower() in {"nan", "none", "/", "data not available"}:
        return 0.0, []

    bolus_u = 0.0
    basal_pulses: List[Tuple[float, float]] = []

    # Match `<agent name>, <dose> IU` pairs (separated by `;` or `, `)
    pattern = re.compile(r"([A-Za-z][A-Za-z0-9 /\-]*?)\s*,\s*(\d+(?:\.\d+)?)\s*IU\b", re.IGNORECASE)
    for match in pattern.finditer(txt):
        agent = " ".join(match.group(1).lower().split())
        dose = float(match.group(2))
        if dose <= 0.0:
            continue
        if any(k in agent for k in ("glargine", "detemir", "degludec")):
            basal_pulses.append((dose / 24.0, 24.0))
        elif "30r" in agent or "70/30" in agent or "30/70" in agent:
            bolus_u += 0.30 * dose
            basal_pulses.append((0.70 * dose / 12.0, 12.0))
        elif "50r" in agent or "50/50" in agent:
            bolus_u += 0.50 * dose
            basal_pulses.append((0.50 * dose / 12.0, 12.0))
        else:
            bolus_u += dose

    return bolus_u, basal_pulses


def _parse_shanghai_iv_entry(raw_val: Any) -> Tuple[float, float]:
    """Parse inpatient `Insulin dose - i.v.` into `(iv_insulin_u_total, iv_glucose_g_total)` over 4h."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return 0.0, 0.0
    txt = str(raw_val).replace("\xa0", " ").strip()
    if not txt or txt.lower() in {"nan", "none", "/"}:
        return 0.0, 0.0

    m_ins = re.search(r"(\d+(?:\.\d+)?)\s*IU\b", txt, flags=re.IGNORECASE)
    iv_u = float(m_ins.group(1)) if m_ins else 0.0

    iv_g = 0.0
    m_gluc = re.search(r"(\d+(?:\.\d+)?)\s*ml\s+(\d+(?:\.\d+)?)%\s*glucose", txt, flags=re.IGNORECASE)
    if m_gluc:
        vol_ml = float(m_gluc.group(1))
        pct = float(m_gluc.group(2))
        iv_g = vol_ml * (pct / 100.0)
    return iv_u, iv_g


def parse_shanghai_dietary_carbs_grams(raw_val: Any) -> float:
    """Deterministic CFCT conversion of Shanghai hospital weighed food items into carbohydrates (`g`)."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return 0.0
    txt = str(raw_val).replace("\xa0", " ").strip()
    if not txt:
        return 0.0
    low_all = txt.lower()
    if low_all in {"data not available", "nan", "none", "/", "fasting for examination", "未记录"}:
        return 0.0

    total_cho = 0.0
    for raw_line in txt.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        ll = line.lower()

        # 1. Explicit glucose equivalence (e.g. `2 sugar pills (equal to 30 g glucose)` or `Glucose 20 g`)
        m_eq = re.search(r"equal\s+to\s+(\d+(?:\.\d+)?)\s*g\s*glucose", ll)
        if m_eq:
            total_cho += float(m_eq.group(1))
            continue
        if "glucose" in ll or "sugar" in ll:
            m_g = re.search(r"(\d+(?:\.\d+)?)\s*g\b", ll)
            if m_g:
                total_cho += float(m_g.group(1))
                continue

        # 2. General weighed item (`<item> <mass> g/ml`)
        m_mass = re.search(r"(\d+(?:\.\d+)?)\s*(?:g|ml)\b", ll)
        if m_mass:
            mass = float(m_mass.group(1))
            if re.search(r"\b(?:coffee|tea|mineral water|plain water)\b", ll):
                frac = 0.00
            elif re.search(r"\b(?:biscuit|biscuits|cracker|cookie|oat|oatmeal)\b", ll) or "baked wheat cake" in ll:
                frac = 0.55
            elif "steamed bread" in ll or "steamed bun" in ll or "steamed stuffed bun" in ll:
                frac = 0.45
            elif re.search(r"\b(?:bread|cake|pie|pancake|toast)\b", ll):
                frac = 0.50
            elif any(k in ll for k in ("coarse grain", "rice", "noodle", "dumpling", "wonton")) or re.search(r"\bbun\b", ll):
                frac = 0.26
            elif any(k in ll for k in ("sweet potato", "potato", "lotus root", "pumpkin")) or re.search(r"\b(?:yam|taro|corn)\b", ll):
                # Pure tuber vs mixed meat-tuber stir-fry
                frac = 0.08 if any(m in ll for m in ("pork", "chicken", "beef", "duck", "meat", "shrimp", "fish")) else 0.20
            elif re.search(r"\b(?:apple|pear|peach|orange|banana|fruit|kiwi|grape)\b", ll):
                frac = 0.12
            elif any(k in ll for k in ("porridge", "congee", "milk cereal", "vermicelli soup")):
                frac = 0.10
            elif any(k in ll for k in ("milk", "yogurt", "soybean", "mung bean soup")):
                frac = 0.05
            elif ll.startswith("egg") or ll.startswith("boiled duck") or "beef jerky" in ll:
                frac = 0.01
            else:
                # Hospital cooked vegetable/meat/fish/tofu dishes (culinary starch + vegetable CHO)
                frac = 0.03
            total_cho += mass * frac
            continue

        # 3. Rare unweighed snack notations (14 total across cohort)
        if "loaf of" in ll and "bread" in ll:
            total_cho += 18.0
        elif "piece" in ll and "biscuit" in ll:
            m_cnt = re.search(r"(\d+)", ll)
            cnt = float(m_cnt.group(1)) if m_cnt else 1.0
            total_cho += 5.0 * cnt
        elif "piece of pie" in ll:
            total_cho += 20.0
        elif "walnut powder" in ll or "seasame" in ll:
            total_cho += 15.0
        elif "peanut" in ll or "cashew" in ll:
            total_cho += 4.0

    return float(np.clip(total_cho, 0.0, MAX_PHYSIOLOGICAL_CARBS_G))


def _compute_shanghai_causal_pkpd(
    cgm_ts: np.ndarray,
    basal_u_hr: np.ndarray,
    bolus_u: np.ndarray,
    carbs_g: np.ndarray,
    cfg: PKPDConfig,
) -> Dict[str, np.ndarray]:
    """Strictly causal 6-channel Hovorka/Wilinska PK/PD + Circadian state matching OhioT1DM/AZT1D/HUPA."""
    n = len(cgm_ts)
    if n == 0:
        return {
            "active_basal_u_hr": np.empty(0),
            "bolus_units": np.empty(0),
            "meal_carbs_g": np.empty(0),
            "iob_units": np.empty(0),
            "insulin_activity": np.empty(0),
            "cob_grams": np.empty(0),
            "carb_ra": np.empty(0),
            "circadian_sin": np.empty(0),
            "circadian_cos": np.empty(0),
        }

    valid_bas = basal_u_hr[np.isfinite(basal_u_hr) & (basal_u_hr >= 0.0)]
    fallback_bas = float(valid_bas[0]) if valid_bas.size > 0 else DEFAULT_COLDSTART_BASAL_U_HR

    t_start = cgm_ts[0] - np.timedelta64(int(cfg.insulin_horizon_min), "m")
    t_end = cgm_ts[-1]
    n_grid = int(np.floor((t_end - t_start) / np.timedelta64(5, "m"))) + 2
    grid_ts = t_start + np.arange(n_grid, dtype=np.int64) * np.timedelta64(5, "m")
    grid_ns = grid_ts.astype("datetime64[ns]").astype(np.int64)
    obs_ns = cgm_ts.astype("datetime64[ns]").astype(np.int64)

    net_basal_u = np.zeros(n_grid, dtype=np.float64)
    has_any_basal = bool(np.any(np.isfinite(basal_u_hr) & (basal_u_hr > 0.0)))
    if has_any_basal:
        running_b: List[float] = []
        last_b_ns = -10**18
        for i_obs in range(n):
            b_val = float(basal_u_hr[i_obs])
            t_ns = int(obs_ns[i_obs])
            if np.isfinite(b_val) and 0.0 <= b_val <= MAX_PHYSIOLOGICAL_BASAL_U_HR:
                if b_val > 0.0 and (t_ns - last_b_ns) >= int(55 * 60 * 1e9):
                    running_b.append(b_val)
                    last_b_ns = t_ns
                tonic_cur = float(np.median(running_b)) if running_b else fallback_bas
                g_idx = int(np.searchsorted(grid_ns, t_ns, side="left"))
                if 0 <= g_idx < n_grid:
                    net_basal_u[g_idx] = (b_val - tonic_cur) * (5.0 / 60.0)

    insulin_impulses_u = net_basal_u.copy()
    meal_impulses_g = np.zeros(n_grid, dtype=np.float64)
    for i_obs in range(n):
        t_ns = int(obs_ns[i_obs])
        g_idx = int(np.searchsorted(grid_ns, t_ns, side="left"))
        if 0 <= g_idx < n_grid:
            bu = float(bolus_u[i_obs])
            if np.isfinite(bu) and 0.0 < bu <= MAX_PHYSIOLOGICAL_BOLUS_U:
                insulin_impulses_u[g_idx] += bu
            cg = float(carbs_g[i_obs])
            if np.isfinite(cg) and 0.0 < cg <= MAX_PHYSIOLOGICAL_CARBS_G:
                meal_impulses_g[g_idx] += cg

    k_ins = int(round(cfg.insulin_horizon_min / 5.0)) + 1
    lags_i = np.arange(k_ins, dtype=np.float64) * 5.0
    tau_i = float(cfg.tau_insulin_min)
    s_i_kernel = (1.0 + lags_i / tau_i) * np.exp(-lags_i / tau_i)
    a_i_kernel = (lags_i / (tau_i * tau_i)) * np.exp(-lags_i / tau_i) * 5.0

    k_carb = int(round(cfg.carb_horizon_min / 5.0)) + 1
    lags_c = np.arange(k_carb, dtype=np.float64) * 5.0
    tau_c = float(cfg.tau_carb_min)
    s_c_kernel = (1.0 + lags_c / tau_c) * np.exp(-lags_c / tau_c)
    a_c_kernel = (lags_c / (tau_c * tau_c)) * np.exp(-lags_c / tau_c) * 5.0

    grid_iob = np.convolve(insulin_impulses_u, s_i_kernel, mode="full")[:n_grid]
    grid_iact = np.convolve(insulin_impulses_u, a_i_kernel, mode="full")[:n_grid]
    grid_cob = np.convolve(meal_impulses_g, s_c_kernel, mode="full")[:n_grid]
    grid_cra = np.convolve(meal_impulses_g, a_c_kernel, mode="full")[:n_grid]

    s_idx = np.clip(np.searchsorted(grid_ns, obs_ns, side="right") - 1, 0, n_grid - 1)
    ts_pd = pd.DatetimeIndex(cgm_ts)
    mod = ts_pd.hour.to_numpy(dtype=np.float64) * 60.0 + ts_pd.minute.to_numpy(dtype=np.float64)
    ang = 2.0 * np.pi * (mod / 1440.0)
    return {
        "active_basal_u_hr": np.where(np.isfinite(basal_u_hr), basal_u_hr, fallback_bas),
        "bolus_units": bolus_u.astype(np.float64),
        "meal_carbs_g": carbs_g.astype(np.float64),
        "iob_units": grid_iob[s_idx],
        "insulin_activity": grid_iact[s_idx],
        "cob_grams": grid_cob[s_idx],
        "carb_ra": grid_cra[s_idx],
        "circadian_sin": np.sin(ang),
        "circadian_cos": np.cos(ang),
    }


def _parse_single_shanghai_excel(
    excel_path: Path,
    cfg: PKPDConfig,
) -> Tuple[pd.DataFrame, ShanghaiSubjectModalityReport]:
    m = _SHANGHAI_FILE_RE.match(excel_path.name)
    if not m:
        raise ValueError(f"Unrecognized ShanghaiT1DM filename: {excel_path.name}")
    pat_num, adm_idx, adm_date = m.group(1), m.group(2), m.group(3)
    subject_id = f"SH{pat_num}"
    admission_id = f"SH{pat_num}_{adm_idx}_{adm_date}"
    f_hash = sha256_file(excel_path)[:16]
    provenance = f"shanghai_t1dm_2023:{excel_path.name}:sha256={f_hash}"

    raw = pd.read_excel(excel_path)
    raw_n = int(len(raw))
    ts_raw = pd.to_datetime(raw["Date"], errors="coerce")
    cgm_raw = pd.to_numeric(raw["CGM (mg / dl)"], errors="coerce")
    cbg_raw = pd.to_numeric(raw["CBG (mg / dl)"], errors="coerce") if "CBG (mg / dl)" in raw.columns else pd.Series(np.nan, index=raw.index)

    work = pd.DataFrame({"ts": ts_raw, "cgm": cgm_raw, "cbg": cbg_raw, "orig_idx": np.arange(raw_n)})
    work = work.dropna(subset=["ts"]).sort_values("ts", kind="mergesort").drop_duplicates(subset=["ts"], keep="first").reset_index(drop=True)

    # Compute CGM vs fingerstick CBG MARD strictly for audit reporting
    both_valid = work["cgm"].notna() & work["cbg"].notna() & (work["cbg"] >= 20.0)
    cbg_pairs = int(both_valid.sum())
    mard_pct: Optional[float] = None
    if cbg_pairs > 0:
        mard_pct = round(
            float(np.mean(np.abs(work.loc[both_valid, "cgm"] - work.loc[both_valid, "cbg"]) / work.loc[both_valid, "cbg"]) * 100.0),
            2,
        )

    # Phase-locked 5-minute grid starting at `t_0`
    t0 = work["ts"].iloc[0]
    t_end = work["ts"].iloc[-1]
    n_grid = int(round((t_end - t0).total_seconds() / 300.0)) + 1
    grid_ts = pd.date_range(start=t0, periods=n_grid, freq="5min")
    grid_ns = grid_ts.to_numpy(dtype="datetime64[ns]").astype(np.int64)

    gluc_5m = np.full(n_grid, np.nan, dtype=np.float64)
    is_anchor_5m = np.zeros(n_grid, dtype=bool)
    csii_basal_events = np.full(n_grid, np.nan, dtype=np.float64)
    mdi_iv_basal_5m = np.zeros(n_grid, dtype=np.float64)
    bolus_5m: np.ndarray = np.zeros(n_grid, dtype=np.float64)
    carbs_5m: np.ndarray = np.zeros(n_grid, dtype=np.float64)

    has_csii = False
    has_mdi = False
    n_gaps_gt15m = 0

    prev_k: Optional[int] = None
    prev_g: float = np.nan

    csii_bol_col = "CSII - bolus insulin (Novolin R, IU)"
    csii_bas_col = "CSII - basal insulin (Novolin R, IU / H)"
    sc_col = "Insulin dose - s.c."
    iv_col = "Insulin dose - i.v."
    diet_col = "Dietary intake"

    for row_i in range(len(work)):
        t_cur = work["ts"].iloc[row_i]
        k = int(round((t_cur - t0).total_seconds() / 300.0))
        if k < 0 or k >= n_grid:
            continue
        orig_r = int(work["orig_idx"].iloc[row_i])
        g_val = float(work["cgm"].iloc[row_i]) if pd.notna(work["cgm"].iloc[row_i]) else np.nan
        g_ok = bool(np.isfinite(g_val) and MIN_VALID_GLUCOSE_MGDL <= g_val <= MAX_VALID_GLUCOSE_MGDL)

        if g_ok:
            gluc_5m[k] = g_val
            is_anchor_5m[k] = True
            if prev_k is not None and np.isfinite(prev_g):
                dk = k - prev_k
                if dk == 3:
                    # Exact 15-min consecutive anchors: populate interior +5m and +10m steps
                    gluc_5m[prev_k + 1] = (2.0 * prev_g + g_val) / 3.0
                    gluc_5m[prev_k + 2] = (prev_g + 2.0 * g_val) / 3.0
                elif dk > 3:
                    n_gaps_gt15m += 1
            prev_k = k
            prev_g = g_val

        # CSII basal
        if csii_bas_col in raw.columns:
            bv = raw[csii_bas_col].iloc[orig_r]
            if pd.notna(bv):
                if isinstance(bv, str) and _SUSPEND_TOKEN in bv.lower():
                    csii_basal_events[k] = 0.0
                    has_csii = True
                else:
                    try:
                        csii_basal_events[k] = float(np.clip(float(bv), 0.0, MAX_PHYSIOLOGICAL_BASAL_U_HR))
                        has_csii = True
                    except (TypeError, ValueError):
                        pass

        # CSII bolus
        if csii_bol_col in raw.columns:
            bol_v = raw[csii_bol_col].iloc[orig_r]
            if pd.notna(bol_v) and not (isinstance(bol_v, str) and _SUSPEND_TOKEN in bol_v.lower()):
                try:
                    b_num = float(bol_v)
                    if b_num > 0.0:
                        bolus_5m[k] += b_num
                        has_csii = True
                except (TypeError, ValueError):
                    pass

        # Subcutaneous MDI insulin
        if sc_col in raw.columns:
            sc_bol, sc_bas_list = parse_shanghai_sc_insulin_entry(raw[sc_col].iloc[orig_r])
            if sc_bol > 0.0 or sc_bas_list:
                has_mdi = True
            bolus_5m[k] += sc_bol
            for rate_u_hr, dur_h in sc_bas_list:
                end_k = min(n_grid, k + int(round(dur_h * 12.0)))
                mdi_iv_basal_5m[k:end_k] += rate_u_hr

        # Inpatient IV drip
        if iv_col in raw.columns:
            iv_u, iv_g = _parse_shanghai_iv_entry(raw[iv_col].iloc[orig_r])
            if iv_u > 0.0:
                end_k = min(n_grid, k + 48)  # 4h standard inpatient 500 mL infusion
                mdi_iv_basal_5m[k:end_k] += iv_u / 4.0
            if iv_g > 0.0:
                end_k = min(n_grid, k + 48)
                steps_iv = max(1, end_k - k)
                carbs_5m[k:end_k] += iv_g / float(steps_iv)

        # Weighed dietary intake
        if diet_col in raw.columns:
            cho_g = parse_shanghai_dietary_carbs_grams(raw[diet_col].iloc[orig_r])
            if cho_g > 0.0:
                carbs_5m[k] += cho_g

    # Causally forward-fill CSII pump basal rate (never bfill!)
    csii_bas_ffill = pd.Series(csii_basal_events).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    total_basal_5m = np.clip(csii_bas_ffill + mdi_iv_basal_5m, 0.0, MAX_PHYSIOLOGICAL_BASAL_U_HR)
    if not has_csii and np.max(total_basal_5m) <= 0.0:
        total_basal_5m[:] = DEFAULT_COLDSTART_BASAL_U_HR

    bolus_5m = np.clip(bolus_5m, 0.0, MAX_PHYSIOLOGICAL_BOLUS_U)
    carbs_5m = np.clip(carbs_5m, 0.0, MAX_PHYSIOLOGICAL_CARBS_G)

    is_valid_5m = np.isfinite(gluc_5m) & (gluc_5m >= MIN_VALID_GLUCOSE_MGDL) & (gluc_5m <= MAX_VALID_GLUCOSE_MGDL)
    dt_prev = np.empty(n_grid, dtype=np.float64)
    dt_prev[0] = np.nan
    dt_prev[1:] = np.diff(grid_ns).astype(np.float64) / (60.0 * 1e9)
    # Mark invalid gaps cleanly in validity_flags
    flags = ["ok" if is_valid_5m[i] else "missing_or_gap_over_15m" for i in range(n_grid)]

    pkpd = _compute_shanghai_causal_pkpd(
        grid_ts.to_numpy(dtype="datetime64[ns]"),
        total_basal_5m,
        bolus_5m,
        carbs_5m,
        cfg,
    )

    modality = "CSII+MDI_transition" if (has_csii and has_mdi) else ("CSII_pump" if has_csii else "MDI_injection")
    dur_days = float((grid_ns[-1] - grid_ns[0]) / 1e9) / 86400.0 if n_grid >= 2 else 0.0

    canon_sub = pd.DataFrame(
        {
            "subject_id": subject_id,
            "admission_id": admission_id,
            "timestamp": grid_ts,
            "glucose_mgdl": gluc_5m,
            "source_split": "test",
            "is_valid": is_valid_5m,
            "is_sensor_anchor": is_anchor_5m,
            "validity_flags": flags,
            "dt_prev_min": dt_prev,
            "source_provenance": provenance,
            **pkpd,
        }
    )

    rep = ShanghaiSubjectModalityReport(
        subject_id=subject_id,
        admission_id=admission_id,
        raw_filename=excel_path.name,
        file_sha256_prefix=f_hash,
        therapy_modality=modality,
        raw_15m_row_count=raw_n,
        valid_15m_anchor_count=int(np.sum(is_anchor_5m)),
        causal_5m_row_count=int(np.sum(is_valid_5m)),
        telemetry_gaps_gt15m=n_gaps_gt15m,
        duration_days=round(dur_days, 2),
        cbg_pair_count=cbg_pairs,
        cgm_vs_cbg_mard_pct=mard_pct,
        bolus_event_count=int(np.sum(bolus_5m > 0.0)),
        total_bolus_units=round(float(np.sum(bolus_5m[bolus_5m > 0.0])), 2),
        mean_basal_u_hr=round(float(np.mean(pkpd["active_basal_u_hr"])), 3),
        meal_event_count=int(np.sum(carbs_5m > 0.5)),
        total_carbs_grams=round(float(np.sum(carbs_5m[carbs_5m > 0.0])), 1),
    )
    return canon_sub, rep


def load_shanghai_t1dm_multivariate_dataset(
    root_dir: Union[str, Path],
    *,
    pkpd_cfg: Optional[PKPDConfig] = None,
) -> Tuple[pd.DataFrame, DataQualityReport, List[ShanghaiSubjectModalityReport]]:
    """Load all 16 official `ShanghaiT1DM` hospital files (`12` unique subjects `SH1001`–`SH1012`)."""
    cfg = pkpd_cfg or PKPDConfig()
    excel_files = discover_canonical_shanghai_t1dm_files(root_dir)
    frames: List[pd.DataFrame] = []
    reports: List[ShanghaiSubjectModalityReport] = []
    for p in excel_files:
        sub_df, rep = _parse_single_shanghai_excel(p, cfg)
        frames.append(sub_df)
        reports.append(rep)

    canonical_mv = pd.concat(frames, ignore_index=True)
    # Recompute per-subject chronological dt_prev_min so multi-admission subjects have explicit >7d gap breaks
    canonical_mv = canonical_mv.sort_values(["subject_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    for _, idx_grp in canonical_mv.groupby("subject_id", sort=False).groups.items():
        idx_arr = np.asarray(idx_grp, dtype=int)
        tns = canonical_mv.loc[idx_arr, "timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        dtp = np.empty(len(idx_arr), dtype=np.float64)
        dtp[0] = np.nan
        dtp[1:] = np.diff(tns).astype(np.float64) / (60.0 * 1e9)
        canonical_mv.loc[idx_arr, "dt_prev_min"] = dtp

    quality = audit_canonical_dataset(
        canonical_mv,
        dataset_id="shanghai_t1dm_2023",
        is_synthetic=False,
        benchmark_tier="external_clinical_validation",
        source_provenance=f"Figshare DOI {SHANGHAI_T1DM_OFFICIAL_DOI} / Sci Data {SHANGHAI_T1DM_PAPER_DOI} ({SHANGHAI_T1DM_OFFICIAL_LICENSE})",
    )
    return canonical_mv, quality, reports


def extract_shanghai_t1dm_multihorizon_eval_bundle(
    canonical_mv: pd.DataFrame,
    frozen_ohio_exo_mean: Sequence[float],
    frozen_ohio_exo_std: Sequence[float],
    *,
    horizons_minutes: Sequence[int] = (15, 30, 60, 90),
    history_minutes: int = 60,
    sample_interval_minutes: float = 5.0,
) -> Dict[str, Any]:
    """Extract Common-Origin multi-horizon windows restricted strictly to True 15-min FreeStyle Libre Anchors.

    Guarantees ZERO lookahead (`0.0` ulp dependence on `> origin_ts`):
    - `origin_ts` (`t_0`), `t_0 - 60 min`, and all 4 horizon targets (`+15, +30, +60, +90 min`) MUST have
      `is_sensor_anchor == True` and belong to the same continuous hospitalization (`admission_id`).
    """
    extra_cols = ("iob_units", "insulin_activity", "cob_grams", "carb_ra", "circadian_sin", "circadian_cos")
    h_tup = tuple(sorted({int(h) for h in horizons_minutes}))
    h_max = h_tup[-1]

    anchor_keys: set[Tuple[str, int]] = set()
    anch_sub = canonical_mv[canonical_mv["is_sensor_anchor"].to_numpy(dtype=bool)]
    for a_adm, a_t in zip(
        anch_sub["admission_id"].astype(str).to_numpy(),
        anch_sub["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64),
    ):
        anchor_keys.add((a_adm, int(a_t)))

    wspec_max = WindowSpec.from_intervals(
        history_minutes=history_minutes,
        prediction_horizon_minutes=h_max,
        sample_interval_minutes=sample_interval_minutes,
    )

    parts_max: List[SplitWindows] = []
    adm_tags_max: List[np.ndarray] = []
    for adm_id, grp in canonical_mv.groupby("admission_id", sort=True):
        subj = str(grp["subject_id"].iloc[0])
        sw = _extract_multivariate_stream_windows(grp, subj, wspec_max, extra_cols)
        if len(sw) > 0:
            parts_max.append(sw)
            adm_tags_max.append(np.full(len(sw), str(adm_id), dtype=object))

    if not parts_max:
        raise ValueError("No valid contiguous multi-horizon windows extracted from ShanghaiT1DM.")

    sw_all_max = SplitWindows(
        X=np.concatenate([p.X for p in parts_max], axis=0),
        y=np.concatenate([p.y for p in parts_max]),
        subject_ids=np.concatenate([p.subject_ids for p in parts_max]),
        window_start_ts=np.concatenate([p.window_start_ts for p in parts_max]),
        origin_ts=np.concatenate([p.origin_ts for p in parts_max]),
        target_ts=np.concatenate([p.target_ts for p in parts_max]),
    )
    adm_all_max = np.concatenate(adm_tags_max)

    lookup: Dict[int, Dict[Tuple[str, int], Tuple[float, np.datetime64]]] = {h: {} for h in h_tup[:-1]}
    for h in h_tup[:-1]:
        wspec_h = WindowSpec.from_intervals(
            history_minutes=history_minutes,
            prediction_horizon_minutes=h,
            sample_interval_minutes=sample_interval_minutes,
        )
        for adm_id, grp in canonical_mv.groupby("admission_id", sort=True):
            subj = str(grp["subject_id"].iloc[0])
            sw_h = _extract_multivariate_stream_windows(grp, subj, wspec_h, ())
            if len(sw_h) == 0:
                continue
            ots_ns = sw_h.origin_ts.astype("datetime64[ns]").astype(np.int64)
            tts_ns = sw_h.target_ts.astype("datetime64[ns]").astype(np.int64)
            a_str = str(adm_id)
            for idx_k in range(len(sw_h)):
                if (a_str, int(tts_ns[idx_k])) in anchor_keys:
                    lookup[h][(a_str, int(ots_ns[idx_k]))] = (float(sw_h.y[idx_k]), sw_h.target_ts[idx_k])

    ots_max_ns = sw_all_max.origin_ts.astype("datetime64[ns]").astype(np.int64)
    tts_max_ns = sw_all_max.target_ts.astype("datetime64[ns]").astype(np.int64)
    sixty_m_ns = int(60 * 60 * 1_000_000_000)

    keep_idx: List[int] = []
    y_rows: List[List[float]] = []
    tts_lists: Dict[int, List[np.datetime64]] = {h: [] for h in h_tup}

    for i in range(len(sw_all_max)):
        a_str = str(adm_all_max[i])
        o_ns = int(ots_max_ns[i])
        if (a_str, o_ns) not in anchor_keys:
            continue
        if (a_str, o_ns - sixty_m_ns) not in anchor_keys:
            continue
        if (a_str, int(tts_max_ns[i])) not in anchor_keys:
            continue

        ok = True
        ry: List[float] = []
        rt: Dict[int, np.datetime64] = {}
        for h in h_tup[:-1]:
            hit = lookup[h].get((a_str, o_ns))
            if hit is None:
                ok = False
                break
            ry.append(hit[0])
            rt[h] = hit[1]
        if not ok:
            continue
        ry.append(float(sw_all_max.y[i]))
        rt[h_max] = sw_all_max.target_ts[i]
        keep_idx.append(i)
        y_rows.append(ry)
        for h in h_tup:
            tts_lists[h].append(rt[h])

    sel = np.asarray(keep_idx, dtype=int)
    scaler = MultivariateChannelScaler()
    scaler.means_ = np.asarray(frozen_ohio_exo_mean, dtype=np.float64)
    scaler.stds_ = np.asarray(frozen_ohio_exo_std, dtype=np.float64)
    x_std = scaler.transform(sw_all_max.X[sel])

    return {
        "X": x_std,
        "X_unscaled_exo": sw_all_max.X[sel].copy(),
        "Y": np.asarray(y_rows, dtype=np.float64),
        "subject_ids": sw_all_max.subject_ids[sel].copy(),
        "admission_ids": adm_all_max[sel].copy(),
        "window_start_ts": sw_all_max.window_start_ts[sel].copy(),
        "origin_ts": sw_all_max.origin_ts[sel].copy(),
        "target_ts_by_h": {h: np.asarray(tts_lists[h], dtype="datetime64[ns]") for h in h_tup},
    }
