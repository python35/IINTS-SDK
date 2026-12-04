"""Which patient backend is supported for which question, as data.

A simulator that offers four patient models without saying what each one is
for pushes the hardest question onto the user: which result may I believe?
This module answers that question in a form a test can read, so a release can
fail on the patient layer instead of drifting silently.

Three things live here:

* ``ACCEPTANCE_BANDS`` - the behavioural requirements, each with its unit, its
  bounds, and whether the bounds come from the literature or are a design
  requirement of this project. A band is about *behaviour*, never about a
  parameter value, because the parameters of these models are not individually
  measurable while their behaviour is.
* ``PATIENT_SUPPORT`` - per backend: a status, the scope it is supported for,
  how it must be constructed, which bands it is required to meet, and which
  bands are declared out of scope with the reason.
* the declared parameter domain per backend, plus the values the benchmark
  actually swept. Those are not the same thing and are kept apart on purpose.

The measured values behind the statuses are in docs/PATIENT_MODEL_SUPPORT_NL.md
and are reproduced by tests/core/test_patient_support_thresholds.py.

Research and education only. No clinical validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Mapping, Sequence, Tuple

__all__ = [
    "ACCEPTANCE_BANDS",
    "AcceptanceBand",
    "PATIENT_SUPPORT",
    "PatientSupport",
    "band",
    "check_parameter_domain",
    "supported_backends",
    "within_band",
]

SupportStatus = Literal["supported", "limited", "unsupported"]
BandOrigin = Literal["literature", "literature_with_margin", "design_requirement"]


@dataclass(frozen=True)
class AcceptanceBand:
    """One behavioural requirement with an inclusive range."""

    key: str
    description: str
    unit: str
    low: float
    high: float
    origin: BandOrigin
    source: str
    protocol: str = ""

    def __post_init__(self) -> None:
        if not self.low <= self.high:
            raise ValueError(f"band {self.key}: low must not exceed high")
        if not self.protocol:
            raise ValueError(f"band {self.key}: a band without a protocol is "
                             "not reproducible")

    def contains(self, value: float) -> bool:
        return bool(self.low <= float(value) <= self.high)


ACCEPTANCE_BANDS: Dict[str, AcceptanceBand] = {
    band.key: band for band in (
        AcceptanceBand(
            key="fasting_drift_24h_mgdl",
            description="largest absolute glucose deviation over 24 h of "
                        "fasting at the patient's own basal rate",
            unit="mg/dL", low=0.0, high=30.0,
            origin="literature",
            source="clinical basal-rate test: the basal rate is judged correct "
                   "when fasting glucose stays inside roughly 30 mg/dL",
            protocol="24 h without meals or boluses at the patient's own "
                     "basal rate, 5 min steps",
        ),
        AcceptanceBand(
            key="fasting_min_glucose_mgdl",
            description="lowest glucose during that same fasting window",
            unit="mg/dL", low=70.0, high=400.0,
            origin="design_requirement",
            source="a patient at its own basal rate must not run into "
                   "hypoglycaemia without any insulin being added",
            protocol="same run as the fasting drift band",
        ),
        AcceptanceBand(
            key="pump_stop_slope_mgdl_per_min",
            description="glucose slope between the first and fourth hour "
                        "after insulin delivery stops",
            unit="mg/dL/min", low=0.20, high=1.20,
            origin="literature_with_margin",
            source="occlusion series report 0.36-0.81 mg/dL/min (mean 0.62) "
                   "after the first hour; the band is widened to allow for "
                   "between-patient variation while still excluding a falling "
                   "or near-flat glucose",
            protocol="8 h with no insulin at all from a steady start, 5 min "
                     "steps; slope taken between hour 1 and hour 4",
        ),
        AcceptanceBand(
            key="realised_isf_ratio",
            description="realised insulin sensitivity divided by the "
                        "configured insulin sensitivity, measured as a paired "
                        "difference with and without a one-unit bolus",
            unit="-", low=0.75, high=1.25,
            origin="design_requirement",
            source="a clinical knob that does not do what it says turns every "
                   "dosing comparison into a comparison of mis-calibration",
            protocol="two identical 8 h runs, one with a 1 U bolus at t=0 and "
                     "one without, 5 min steps; the largest separation between "
                     "them divided by the bolus size. The pairing matters: a "
                     "self-regulating backend would otherwise be credited for "
                     "returning to its own set point",
        ),
        AcceptanceBand(
            key="plasma_insulin_tmax_minutes",
            description="time from a bolus to the plasma-insulin peak",
            unit="min", low=40.0, high=90.0,
            origin="literature",
            source="rapid-acting analogues peak around 40-60 min in adults; "
                   "Ruan et al. report 59.2 +/- 14.4 min in children "
                   "(DOI 10.1007/s00125-014-3483-6)",
            protocol="6 h after a 1 U bolus, 1 min steps, plasma insulin read "
                     "from the model state",
        ),
        AcceptanceBand(
            key="basal_dose_response_range_mgdl",
            description="spread of end-of-window glucose over basal rates of "
                        "0.5x to 1.5x the configured rate",
            unit="mg/dL", low=20.0, high=400.0,
            origin="design_requirement",
            source="a pump simulator in which the basal rate has no "
                   "measurable effect cannot be used to study basal titration",
            protocol="three 12 h runs at 0.5x, 1.0x and 1.5x the configured "
                     "basal rate, 5 min steps, spread of the final glucose. "
                     "The patient is built once and the pump is reprogrammed, "
                     "which is the titration question. Building a new patient "
                     "per rate asks a different question and gives 0 mg/dL for "
                     "the Hovorka backends, because their sensitivity scale is "
                     "derived from the basal rate at construction",
        ),
        AcceptanceBand(
            key="matched_meal_deviation_6h_mgdl",
            description="glucose deviation from baseline six hours after a "
                        "carbohydrate-ratio-matched meal",
            unit="mg/dL", low=-30.0, high=30.0,
            origin="design_requirement",
            source="a meal covered by its own declared ratio must return the "
                   "patient to where it started",
            protocol="60 g of carbohydrate at t=0 with a bolus of 60 g divided "
                     "by the patient's own carbohydrate ratio, 6 h, 5 min steps",
        ),
        AcceptanceBand(
            key="matched_meal_min_glucose_mgdl",
            description="lowest glucose after that same matched meal",
            unit="mg/dL", low=70.0, high=400.0,
            origin="design_requirement",
            source="a correctly matched bolus must not cause hypoglycaemia",
            protocol="same run as the matched-meal deviation band",
        ),
    )
}

# Physiologically plausible domain for the clinical knobs these backends share.
# This is the domain in which a value is *allowed*, not the range in which the
# behaviour has been checked; see `verified_values` for that.
_CLINICAL_DOMAIN: Dict[str, Tuple[float, float]] = {
    "insulin_sensitivity": (10.0, 150.0),      # mg/dL per unit
    "carb_factor": (3.0, 30.0),                # grams per unit
    "basal_insulin_rate": (0.05, 3.0),         # units per hour
    "initial_glucose": (40.0, 400.0),          # mg/dL
}


@dataclass(frozen=True)
class PatientSupport:
    """Support statement for one patient backend."""

    backend: str
    status: SupportStatus
    scope: str
    construction: str
    required_bands: Tuple[str, ...]
    out_of_scope: Mapping[str, str] = field(default_factory=dict)
    parameter_domain: Mapping[str, Tuple[float, float]] = field(default_factory=dict)
    verified_values: Mapping[str, Tuple[float, ...]] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        unknown = [key for key in self.required_bands if key not in ACCEPTANCE_BANDS]
        unknown += [key for key in self.out_of_scope if key not in ACCEPTANCE_BANDS]
        if unknown:
            raise ValueError(f"{self.backend}: unknown band(s) {sorted(set(unknown))}")
        overlap = set(self.required_bands) & set(self.out_of_scope)
        if overlap:
            raise ValueError(
                f"{self.backend}: band(s) both required and out of scope: "
                f"{sorted(overlap)}")


PATIENT_SUPPORT: Dict[str, PatientSupport] = {
    support.backend: support for support in (
        PatientSupport(
            backend="hovorka_calibrated",
            status="supported",
            scope="Physiological studies: basal titration, correction dosing, "
                  "pump failure and occlusion, meal response, controller "
                  "comparisons in which the patient must not be the "
                  "confounder.",
            construction="HovorkaPatientModel.from_clinical_targets("
                         "insulin_sensitivity=..., target_glucose_mgdl=..., "
                         "auto_carb_factor=True)",
            required_bands=tuple(ACCEPTANCE_BANDS),
            parameter_domain=dict(
                _CLINICAL_DOMAIN,
                target_glucose_mgdl=(80.0, 180.0),
            ),
            verified_values={"insulin_sensitivity": (40.0, 50.0, 60.0)},
            notes=(
                "The basal rate is a derived quantity here, not an input: it "
                "follows from the fasting balance at the target glucose. "
                "Passing basal_insulin_rate to this constructor defeats the "
                "calibration.",
                "Construction runs short simulations and is therefore slower "
                "than the plain constructor; store patient.calibration and "
                "replay it with HovorkaCalibration.build().",
            ),
        ),
        PatientSupport(
            backend="hovorka",
            status="limited",
            scope="Only as the mechanism behind the calibrated variant, or "
                  "with an insulin sensitivity of exactly 50 mg/dL/U at a "
                  "basal rate of 0.8 U/h, where the shipped scale happens to "
                  "balance.",
            construction="HovorkaPatientModel(...) with the basal rate as an "
                         "input",
            required_bands=(
                "fasting_drift_24h_mgdl",
                "fasting_min_glucose_mgdl",
                "pump_stop_slope_mgdl_per_min",
                "plasma_insulin_tmax_minutes",
                "basal_dose_response_range_mgdl",
                "matched_meal_min_glucose_mgdl",
            ),
            out_of_scope={
                "realised_isf_ratio":
                    "the sensitivity scale is derived from the basal rate "
                    "during construction, so a one-unit correction realises "
                    "only 0.73 of the configured sensitivity",
                "matched_meal_deviation_6h_mgdl":
                    "the mis-scaled sensitivity over-corrects the matched "
                    "meal and leaves the patient 45.6 mg/dL below baseline "
                    "after six hours",
            },
            parameter_domain=dict(_CLINICAL_DOMAIN),
            verified_values={"insulin_sensitivity": (30.0, 40.0, 50.0, 60.0, 80.0)},
            notes=(
                "Kept for reproducibility of earlier studies and because the "
                "calibrated variant is built on it.",
                "The fasting bands are met at the declared operating point "
                "only. The sensitivity scale is solved from the basal rate, so "
                "a different insulin sensitivity breaks the fasting "
                "equilibrium: at ISF 40 the 24 h drift is 71.5 mg/dL and at "
                "ISF 60 it is 44.8 mg/dL. That is pinned separately by "
                "test_plain_hovorka_breaks_the_fasting_band_off_its_operating_"
                "point.",
            ),
        ),
        PatientSupport(
            backend="bergman",
            status="limited",
            scope="Software and controller work, and since R4 also fasting, "
                  "basal titration and pump-failure behaviour: endogenous "
                  "production is now suppressible by insulin, so stopping the "
                  "pump produces a clinical rise instead of a return to Gb. "
                  "Not for correction-dosing comparisons.",
            construction="BergmanPatientModel(...)",
            required_bands=(
                "fasting_drift_24h_mgdl",
                "fasting_min_glucose_mgdl",
                "pump_stop_slope_mgdl_per_min",
                "plasma_insulin_tmax_minutes",
                "basal_dose_response_range_mgdl",
                "matched_meal_deviation_6h_mgdl",
                "matched_meal_min_glucose_mgdl",
            ),
            out_of_scope={
                "realised_isf_ratio":
                    "a one-unit correction realises about a tenth of the "
                    "configured sensitivity, so this backend cannot be used "
                    "for correction-dosing comparisons",
            },
            parameter_domain=dict(_CLINICAL_DOMAIN),
            verified_values={"insulin_sensitivity": (30.0, 40.0, 50.0, 60.0, 80.0)},
            notes=(
                "The fasting band is met by construction, not by physiology: "
                "the equilibrium is placed at the initial glucose. Passing it "
                "is therefore not evidence of realism for this backend.",
                "insulin_action_reference='plasma_ib' restores the direction "
                "of the basal response but not its size.",
            ),
        ),
        PatientSupport(
            backend="advanced",
            status="limited",
            scope="Studies that need the extra compartments - exercise, "
                  "illness, dawn phenomenon, residual beta-cell mass - and "
                  "that read the result qualitatively.",
            construction="AdvancedMetabolicModel(...)",
            required_bands=(
                "fasting_drift_24h_mgdl",
                "fasting_min_glucose_mgdl",
                "pump_stop_slope_mgdl_per_min",
                "plasma_insulin_tmax_minutes",
                "basal_dose_response_range_mgdl",
                "matched_meal_deviation_6h_mgdl",
                "matched_meal_min_glucose_mgdl",
            ),
            out_of_scope={
                "realised_isf_ratio":
                    "a one-unit correction realises 0.08 of the configured "
                    "sensitivity, so this backend cannot be used for "
                    "correction-dosing comparisons",
            },
            parameter_domain=dict(_CLINICAL_DOMAIN),
            verified_values={"insulin_sensitivity": (30.0, 40.0, 50.0, 60.0, 80.0)},
            notes=(
                "Unlike the Bergman core it does produce a clinical pump-stop "
                "rise (0.43 mg/dL/min), which is why its scope is wider.",
            ),
        ),
        PatientSupport(
            backend="custom",
            status="limited",
            scope="Software-path work and teaching, plus fasting and basal "
                  "behaviour: since M1/M2 the model has an endogenous "
                  "production term, so a programmed basal no longer acts as a "
                  "permanent subtraction. It has no plasma-insulin state, so "
                  "nothing may be claimed about insulin pharmacokinetics.",
            construction="CustomPatientModel(...)  # endogenous_production_scale=1.0",
            required_bands=(
                "fasting_drift_24h_mgdl",
                "fasting_min_glucose_mgdl",
                "pump_stop_slope_mgdl_per_min",
                "realised_isf_ratio",
                "basal_dose_response_range_mgdl",
                "matched_meal_deviation_6h_mgdl",
                "matched_meal_min_glucose_mgdl",
            ),
            out_of_scope={
                "plasma_insulin_tmax_minutes":
                    "the backend exposes no plasma-insulin state, so the peak "
                    "time is not defined; it models insulin action directly",
            },
            parameter_domain=dict(_CLINICAL_DOMAIN),
            notes=(
                "The endogenous production term (M1/M2) balances the "
                "programmed basal exactly, and the patient is constructed "
                "already carrying the basal insulin of the preceding action "
                "window, so a fasting run starts in steady state.",
                "Pass endogenous_production_scale=0.0 to reproduce the "
                "behaviour before that repair, where a programmed basal "
                "acted as a permanent subtraction.",
            ),
        ),
    )
}


def band(key: str) -> AcceptanceBand:
    """Look up one acceptance band."""
    try:
        return ACCEPTANCE_BANDS[key]
    except KeyError:
        raise KeyError(
            f"Unknown acceptance band: {key}. "
            f"Known: {sorted(ACCEPTANCE_BANDS)}") from None


def within_band(key: str, value: float) -> bool:
    """Is a measured value inside its band?"""
    return band(key).contains(value)


def supported_backends() -> Tuple[str, ...]:
    """Backends that carry no out-of-scope bands at all."""
    return tuple(name for name, support in PATIENT_SUPPORT.items()
                 if support.status == "supported")


def check_parameter_domain(backend: str, **values: float) -> Sequence[str]:
    """Advisory check of clinical knobs against the declared domain.

    Returns a list of human-readable violations; an empty list means every
    given value lies inside its declared range. This is deliberately advisory
    rather than enforced in the constructors: the SDK accepts a wider range
    than it has verified, and silently clamping a value would hide exactly the
    kind of mistake this register exists to surface.
    """
    try:
        support = PATIENT_SUPPORT[backend]
    except KeyError:
        raise KeyError(
            f"Unknown backend: {backend}. "
            f"Known: {sorted(PATIENT_SUPPORT)}") from None
    violations = []
    for name, value in values.items():
        bounds = support.parameter_domain.get(name)
        if bounds is None:
            continue
        low, high = bounds
        if not low <= float(value) <= high:
            violations.append(
                f"{backend}.{name} = {value:g} lies outside the declared "
                f"domain [{low:g}, {high:g}]")
    return violations
