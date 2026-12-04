"""UVA/Padova (`simglucose`, Dalla Man et al. 2008) 30-Patient Cohort Interoperability Bridge.

Exposes the 30 open-source `simglucose` virtual patients (`child#001..#010`,
`adolescent#001..#010`, `adult#001..#010`) with their exact steady-state basal
infusion rates ($u_{\\mathrm{basal}} = u_{2ss} \\cdot BW / 100$ U/hr) and published
`Quest.csv` clinical parameters (`CR`, `CF`, `TDI`, `Age`, `BW`, `Gb`) to both
`iints.core.simulator.Simulator` and `iints.sdk2`.

Regulatory & Safety Boundary:
`CLINICAL_USE = False`, `MEDICAL_DEVICE = False`. While the commercial 2008 UVA/Padova
T1DMS was accepted by the FDA for specific pre-clinical contexts, neither `simglucose`
nor `IINTS` inherits regulatory clearance. Strictly for research and education.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np

from iints.core.patient.patient_factory import (
    SIMGLUCOSE_AVAILABLE,
    PatientFactory,
    SimglucosePatientWrapper,
)
from iints.sdk2.contracts import PatientSpec

__all__ = [
    "CLINICAL_USE",
    "MEDICAL_DEVICE",
    "AgeGroup",
    "UVAPadovaPatientRecord",
    "is_simglucose_available",
    "list_uva_padova_patients",
    "create_uva_padova_patient",
    "build_uva_padova_sdk2_cohort",
]

CLINICAL_USE: bool = False
MEDICAL_DEVICE: bool = False

AgeGroup = Literal["child", "adolescent", "adult"]


@dataclass(frozen=True)
class UVAPadovaPatientRecord:
    patient_name: str
    age_group: AgeGroup
    age_years: float
    body_weight_kg: float
    fasting_glucose_mgdl: float
    basal_rate_u_per_hr: float
    tdi_units_per_day: float
    quest_cr_g_per_u: float
    quest_cf_mgdl_per_u: float
    isf_1800_mgdl_per_u: float
    clinical_use: bool = False
    medical_device: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_simglucose_available() -> bool:
    return bool(SIMGLUCOSE_AVAILABLE)


def list_uva_padova_patients(
    age_group: Optional[AgeGroup] = None,
) -> List[UVAPadovaPatientRecord]:
    """Return metadata for all 30 UVA/Padova (`simglucose`) virtual patients."""
    if not SIMGLUCOSE_AVAILABLE:
        raise ImportError(
            "simglucose is not installed in this Python environment. "
            "Install with `pip install --no-deps simglucose`."
        )
    records: List[UVAPadovaPatientRecord] = []
    for name in PatientFactory.SIMGLUCOSE_PATIENTS:
        prof = SimglucosePatientWrapper.uva_padova_profile(name)
        grp = str(prof["age_group"])
        if age_group is not None and grp != age_group:
            continue
        records.append(
            UVAPadovaPatientRecord(
                patient_name=str(prof["patient_name"]),
                age_group=grp,  # type: ignore[arg-type]
                age_years=float(prof["age_years"]),
                body_weight_kg=float(prof["body_weight_kg"]),
                fasting_glucose_mgdl=float(prof["fasting_glucose_mgdl"]),
                basal_rate_u_per_hr=float(prof["basal_rate_u_per_hr"]),
                tdi_units_per_day=float(prof["tdi_units_per_day"]),
                quest_cr_g_per_u=float(prof["quest_cr_g_per_u"]),
                quest_cf_mgdl_per_u=float(prof["quest_cf_mgdl_per_u"]),
                isf_1800_mgdl_per_u=float(prof["isf_1800_mgdl_per_u"]),
            )
        )
    return records


def create_uva_padova_patient(
    patient_name: str = "adult#001",
    *,
    isf_mode: Literal["quest_cf", "1800_rule"] = "quest_cf",
    dia_minutes: float = 300.0,
    carb_absorption_minutes: float = 240.0,
) -> SimglucosePatientWrapper:
    """Create a steady-state calibrated UVA/Padova `SimglucosePatientWrapper`."""
    return SimglucosePatientWrapper.from_uva_padova_profile(
        patient_name=patient_name,
        isf_mode=isf_mode,
        insulin_action_duration=dia_minutes,
        carb_absorption_duration_minutes=carb_absorption_minutes,
    )


def build_uva_padova_sdk2_cohort(
    *,
    age_groups: Sequence[AgeGroup] = ("child", "adolescent", "adult"),
    isf_mode: Literal["quest_cf", "1800_rule"] = "quest_cf",
    unseen_fraction: float = 0.30,
    seed: int = 42,
) -> List[PatientSpec]:
    """Build `sdk2` `PatientSpec` objects covering the selected UVA/Padova age strata."""
    rng = np.random.default_rng(seed)
    specs: List[PatientSpec] = []
    for grp in age_groups:
        pts = list_uva_padova_patients(age_group=grp)
        n_g = len(pts)
        if n_g == 0:
            continue
        n_unseen = max(1, int(round(n_g * unseen_fraction))) if unseen_fraction > 0 else 0
        unseen_indices = set(rng.choice(n_g, size=min(n_g, n_unseen), replace=False).tolist())
        for idx, rec in enumerate(pts):
            split: Literal["dev", "unseen"] = "unseen" if idx in unseen_indices else "dev"
            isf_val = (
                rec.isf_1800_mgdl_per_u
                if isf_mode == "1800_rule"
                else rec.quest_cf_mgdl_per_u
            )
            specs.append(
                PatientSpec(
                    model="simglucose",
                    profile=rec.patient_name,
                    split=split,
                    initial_glucose_mgdl=float(np.clip(rec.fasting_glucose_mgdl, 45.0, 340.0)),
                    basal_u_per_h=float(np.clip(rec.basal_rate_u_per_hr, 0.1, 8.0)),
                    insulin_sensitivity_mgdl_per_u=float(np.clip(isf_val, 5.1, 249.0)),
                    carb_factor_g_per_u=float(np.clip(rec.quest_cr_g_per_u, 2.1, 59.0)),
                )
            )
    return specs
