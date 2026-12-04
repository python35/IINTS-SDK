"""IINTS External Diabetes Simulator & Open-Source AID Ecosystem Interoperability (`iints.interop`).

Provides standards-based research couplings between `IINTS-AF SDK` (including the
`3,196 B` Generation `v2` INT8 forecaster) and established external ecosystems:

1. **UVA/Padova (`simglucose` Dalla Man 2008) 30-Patient Cohort** (`simglucose_bridge`):
   10 children, 10 adolescents, 10 adults at exact steady-state physiological basal.
2. **OpenAPS `oref0`/`oref1` / AndroidAPS / Trio JSON Wire Protocol** (`openaps_oref`):
   `glucose.json` + `profile.json` + `iob.json` + `meal.json` -> `enact/suggested.json`
   with `predBGs` (`IOB`, `COB`, `UAM`, `ZT`, `IINTS_V2`, `IINTS_PI90_LO`) and causal
   PISA / post-PISA false-UAM SMB quarantine.
3. **Nightscout & `CGMSim` v1–v3 JSON Payload Bridge** (`nightscout_cgmsim`):
   Zero-dependency `entries.json` / `treatments.json` <-> `IINTS` DataFrame & OpenAPS.
4. **OpenAI `Gymnasium` Closed-Loop RL & Control Environment** (`gym_env`):
   `IINTSClosedLoopGymEnv` (`reset`/`step`) across `simglucose`, `hovorka`, and `bergman`.
5. **Causal `ReplayBG`-Style Counterfactual Clinical Digital Twin** (`replay_twin`):
   Zero-leakage temporal split calibration + 19-state Hovorka net-effect replay.

Safety Boundary: `CLINICAL_USE = False`, `MEDICAL_DEVICE = False`. In-silico research only.
"""

from __future__ import annotations

from typing import Any, Dict, List

from iints.core.patient.patient_factory import BERGMAN_AVAILABLE, HOVORKA_AVAILABLE
from iints.interop.gym_env import (
    GYMNASIUM_AVAILABLE,
    IINTSClosedLoopGymEnv,
    magni_glycemic_risk,
)
from iints.interop.nightscout_cgmsim import (
    dataframe_to_nightscout_bundle,
    nightscout_to_dataframe,
    nightscout_to_openaps_inputs,
)
from iints.interop.openaps_oref import (
    OpenAPSOref1WireBridgeAlgorithm,
    compute_openaps_oref1_suggested,
    parse_openaps_inputs,
)
from iints.interop.replay_twin import (
    CalibratedClinicalReplayTwin,
    ReplayTwinSummary,
    compute_consensus_glycemic_metrics,
)
from iints.interop.simglucose_bridge import (
    UVAPadovaPatientRecord,
    build_uva_padova_sdk2_cohort,
    create_uva_padova_patient,
    is_simglucose_available,
    list_uva_padova_patients,
)

__all__ = [
    "CLINICAL_USE",
    "MEDICAL_DEVICE",
    "GYMNASIUM_AVAILABLE",
    "UVAPadovaPatientRecord",
    "is_simglucose_available",
    "list_uva_padova_patients",
    "create_uva_padova_patient",
    "build_uva_padova_sdk2_cohort",
    "parse_openaps_inputs",
    "compute_openaps_oref1_suggested",
    "OpenAPSOref1WireBridgeAlgorithm",
    "nightscout_to_dataframe",
    "dataframe_to_nightscout_bundle",
    "nightscout_to_openaps_inputs",
    "magni_glycemic_risk",
    "IINTSClosedLoopGymEnv",
    "compute_consensus_glycemic_metrics",
    "ReplayTwinSummary",
    "CalibratedClinicalReplayTwin",
    "list_external_couplings",
]

CLINICAL_USE: bool = False
MEDICAL_DEVICE: bool = False


def list_external_couplings() -> List[Dict[str, Any]]:
    """Return live status and capabilities of all external diabetes simulator & AID couplings."""
    sg_ok = is_simglucose_available()
    return [
        {
            "coupling_id": "uva_padova_simglucose_30vp",
            "ecosystem": "simglucose (2008 Dalla Man / UVA-Padova 13-State ODE)",
            "available": sg_ok,
            "cohort_size": 30 if sg_ok else 0,
            "strata": ["child#001..#010", "adolescent#001..#010", "adult#001..#010"],
            "protocol": "Python PatientFactory / sdk2 PatientSpec / CLI --patient-model simglucose",
            "clinical_use": False,
        },
        {
            "coupling_id": "openaps_oref1_json_wire",
            "ecosystem": "OpenAPS oref0/oref1, AndroidAPS, Trio",
            "available": True,
            "protocol": "glucose.json + profile.json + iob.json + meal.json -> enact/suggested.json",
            "v2_extensions": ["predBGs.IINTS_V2", "predBGs.IINTS_PI90_LO", "iints_v2_guard"],
            "clinical_use": False,
        },
        {
            "coupling_id": "nightscout_cgmsim_json",
            "ecosystem": "Nightscout REST / CGMSim v1-v3",
            "available": True,
            "protocol": "entries.json + treatments.json <-> IINTS 5-min DataFrame & OpenAPS",
            "clinical_use": False,
        },
        {
            "coupling_id": "gymnasium_closed_loop_env",
            "ecosystem": "Farama Gymnasium RL & Control API",
            "available": bool(GYMNASIUM_AVAILABLE),
            "backends": [
                name
                for name, ok in (
                    ("simglucose", sg_ok),
                    ("hovorka", HOVORKA_AVAILABLE),
                    ("bergman", BERGMAN_AVAILABLE),
                )
                if ok
            ],
            "protocol": "reset(seed) -> (obs, info) / step(action) -> (obs, reward, term, trunc, info)",
            "clinical_use": False,
        },
        {
            "coupling_id": "replay_twin_counterfactual",
            "ecosystem": "ReplayBG / UVA Net-Effect Counterfactual Clinical Replay",
            "available": bool(HOVORKA_AVAILABLE),
            "cohorts_supported": ["OhioT1DM", "AZT1D", "HUPA-UCM", "ShanghaiT1DM", "Generic CSV/Nightscout"],
            "protocol": "Strict causal t < t_split DigitalTwinCalibrator + 19-state Hovorka net-effect replay",
            "clinical_use": False,
        },
    ]
