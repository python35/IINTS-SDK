"""Offline Clinical Research & Telemetry Curation Bridge for Local MedGemma 2 / Gemma 4 (`Ollama`).

Connects IINTS-SDK to a local Ollama server (`http://127.0.0.1:11434`, backed by `D:\\AI\\Ollama-models`)
to run **MedGemma 2** (`medgemma2` / `medgemma`) or **Gemma 4** (`gemma4:12b`) strictly **outside**
the real-time insulin control loop for three auditable research workflows:

1. **Structured Meal & Macronutrient Parsing (`extract_structured_meal_log`):**
   Converts free-text clinical dietary diaries into bounded macronutrient estimates (`carbs_g`, `protein_g`,
   `fat_g`, `absorption_speed`) with hard physiological range clamps (`[0, 400] g`).
2. **Clinical Trial Device-Issue Triage (`triage_device_issue_note`):**
   Maps unstructured clinical trial device logs (e.g. `PEDAPDeviceIssue.txt`, `AIDEDeviceIssue.txt`)
   into IINTS `Simulator` stress-test primitives (`pisa_sensor_compression`, `infusion_set_occlusion`,
   `sensor_dropout_or_warmup`, `adhesive_or_site_skin`, `pump_hardware_or_cartridge`, `other`).
3. **Numerically Grounded Episode Audit (`audit_episode_with_medgemma`):**
   Generates a structured research summary from verified IINTS simulation/replay metrics and audits
   every number in the LLM output against the input telemetry dictionary to flag hallucinations.

Safety Boundary:
- `clinical_use = False`, `medical_device = False`, `allowed_in_realtime_dosing_loop = False`.
- Never used to compute or modify an insulin dose.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
from ipaddress import ip_address
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import urllib.error
import urllib.request
from urllib.parse import urlparse

__all__ = [
    "PREFERRED_MEDGEMMA_MODELS",
    "StructuredMealEstimate",
    "MealPhotoVisionEstimate",
    "DeviceIssueTriage",
    "GroundedEpisodeAudit",
    "LocalMedGemmaClient",
    "verify_numerical_grounding",
]

PREFERRED_MEDGEMMA_MODELS: tuple[str, ...] = (
    "medgemma2:latest",
    "medgemma2",
    "medgemma2:e4b",
    "medgemma2:4b",
    "medgemma2:26b",
)

AbsorptionSpeed = Literal["fast", "medium", "slow"]
DeviceIssueCategory = Literal[
    "infusion_set_occlusion",
    "pisa_sensor_compression",
    "sensor_dropout_or_warmup",
    "adhesive_or_site_skin",
    "pump_hardware_or_cartridge",
    "other",
]

ALLOWED_DEVICE_CATEGORIES = {
    "infusion_set_occlusion",
    "pisa_sensor_compression",
    "sensor_dropout_or_warmup",
    "adhesive_or_site_skin",
    "pump_hardware_or_cartridge",
    "other",
}


def _validate_local_ollama_base_url(base_url: str) -> str:
    parsed = urlparse(base_url.rstrip("/"))
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid Ollama base_url: {base_url!r}")
    if parsed.username or parsed.password:
        raise ValueError("URL credentials are not permitted in local Ollama base_url.")
    host = parsed.hostname
    if host != "localhost":
        try:
            if not ip_address(host).is_loopback:
                raise ValueError("LocalMedGemmaClient only permits loopback/localhost Ollama endpoints by default.")
        except ValueError as exc:
            if "loopback" in str(exc):
                raise
            raise ValueError(f"Non-loopback host '{host}' rejected for offline clinical data privacy.") from exc
    return parsed.geturl()


def _extract_first_json_object(raw_text: str) -> Dict[str, Any]:
    txt = raw_text.strip()
    m_fence = re.search(r"```(?:json)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if m_fence:
        txt = m_fence.group(1).strip()
    elif txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    decoder = json.JSONDecoder()
    idx = txt.find("{")
    while idx >= 0:
        try:
            obj, _ = decoder.raw_decode(txt, idx)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        idx = txt.find("{", idx + 1)
    raise ValueError(f"Model response did not contain a valid JSON object: {raw_text[:200]!r}")


def _clamp_finite(val: Any, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(fv):
        return default
    return min(hi, max(lo, fv))


def verify_numerical_grounding(
    text: str,
    source_metrics: Dict[str, Any],
    *,
    rel_tol: float = 0.02,
    abs_tol: float = 0.15,
    exempt_constants: Sequence[float] = (0.0, 1.0, 2.0, 5.0, 15.0, 30.0, 54.0, 60.0, 70.0, 90.0, 180.0, 250.0),
) -> List[float]:
    """Return any numeric literal in `text` that cannot be matched to `source_metrics` or consensus thresholds."""
    allowed_vals: List[float] = [float(c) for c in exempt_constants]

    def _collect(obj: Any) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float)):
            fv = float(obj)
            if math.isfinite(fv):
                allowed_vals.append(fv)
                allowed_vals.append(round(fv, 1))
                allowed_vals.append(round(fv, 2))
        elif isinstance(obj, dict):
            for v in obj.values():
                _collect(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _collect(v)

    _collect(source_metrics)

    ungrounded: List[float] = []
    for match in re.finditer(r"(?<![A-Za-z0-9_])[-+]?\d+(?:[.,]\d+)?(?![A-Za-z0-9_])", text):
        token = match.group(0).replace(",", ".")
        try:
            num = float(token)
        except ValueError:
            continue
        if not math.isfinite(num):
            continue
        matched = any(
            math.isclose(num, ref, rel_tol=rel_tol, abs_tol=abs_tol)
            for ref in allowed_vals
        )
        if not matched:
            ungrounded.append(num)
    return ungrounded


@dataclass(frozen=True)
class StructuredMealEstimate:
    raw_note: str
    carbs_g: float
    protein_g: float
    fat_g: float
    absorption_speed: AbsorptionSpeed
    confidence: float
    rationale: str
    model_used: str
    elapsed_seconds: float
    clinical_use: bool = False
    medical_device: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MealPhotoVisionEstimate:
    image_path: str
    detected_dish: str
    calories_kcal: float
    carbs_g: float
    protein_g: float
    fat_g: float
    absorption_speed: AbsorptionSpeed
    suggested_tau_carb_min: float
    confidence: float
    model_used: str
    elapsed_seconds: float
    clinical_use: bool = False
    medical_device: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DeviceIssueTriage:
    raw_note: str
    category: DeviceIssueCategory
    recommended_simulator_stress_event: str
    severity: Literal["low", "moderate", "high"]
    confidence: float
    rationale: str
    model_used: str
    elapsed_seconds: float
    clinical_use: bool = False
    medical_device: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GroundedEpisodeAudit:
    summary_nl: str
    key_risks: List[str]
    ungrounded_numbers: List[float]
    is_numerically_grounded: bool
    model_used: str
    elapsed_seconds: float
    clinical_use: bool = False
    medical_device: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LocalMedGemmaClient:
    """Loopback-only Ollama client strictly pinned to Google MedGemma 2 (`medgemma2`)."""

    clinical_use: bool = False
    medical_device: bool = False
    allowed_in_realtime_dosing_loop: bool = False

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: Optional[str] = None,
        timeout_seconds: float = 120.0,
        *,
        strict_medgemma2_only: bool = True,
    ) -> None:
        self.base_url = _validate_local_ollama_base_url(base_url)
        if strict_medgemma2_only and model is not None and "medgemma2" not in model.lower():
            raise ValueError(
                f"Strict MedGemma 2 policy active: model={model!r} rejected (expected 'medgemma2' variant)."
            )
        self.requested_model = model
        self.timeout_seconds = float(timeout_seconds)
        self.strict_medgemma2_only = bool(strict_medgemma2_only)

    def list_installed_models(self) -> List[str]:
        req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=min(10.0, self.timeout_seconds)) as resp:  # nosec B310 - loopback validated
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models") or []
        return [str(m.get("name", "")) for m in models if m.get("name")]

    def resolve_model(self) -> str:
        installed = self.list_installed_models()
        if not installed:
            raise RuntimeError("No models found in local Ollama store (`D:\\AI\\Ollama-models`).")
        if self.requested_model:
            if self.requested_model in installed:
                return self.requested_model
            for m in installed:
                if m.startswith(self.requested_model):
                    return m
            raise RuntimeError(f"Requested model {self.requested_model!r} not in installed Ollama models: {installed}")
        installed_lower = {m.lower(): m for m in installed}
        for pref in PREFERRED_MEDGEMMA_MODELS:
            if pref.lower() in installed_lower:
                return installed_lower[pref.lower()]
        for m in installed:
            if "medgemma2" in m.lower():
                return m
        if self.strict_medgemma2_only:
            raise RuntimeError(
                f"MedGemma 2 ('medgemma2') is nog niet geïnstalleerd in D:\\AI\\Ollama-models (gevonden: {installed}). "
                "Fallback naar gemma4:12b is uitgeschakeld. Voer D:\\AI\\start_ollama_arc_gpu_and_pull_medgemma2.ps1 "
                "(of `D:\\AI\\Ollama\\ollama.exe pull medgemma2`) uit om MedGemma 2 lokaal te installeren."
            )
        return installed[0]

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        images_b64: Optional[Sequence[str]] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> Tuple[Dict[str, Any], str, float]:
        model_name = self.resolve_model()
        req_dict: Dict[str, Any] = {
            "model": model_name,
            "system": system_prompt,
            "prompt": user_prompt,
            "format": "json",
            "stream": False,
            "think": False,
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_tokens),
            },
        }
        if images_b64:
            req_dict["images"] = list(images_b64)
        body = json.dumps(req_dict).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:  # nosec B310 - loopback validated
            raw_resp = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        raw_text = str(raw_resp.get("response", ""))
        return _extract_first_json_object(raw_text), model_name, dt

    def extract_structured_meal_log(self, meal_note: str) -> StructuredMealEstimate:
        sys_p = (
            "You are a clinical nutrition data curator for offline Type 1 Diabetes research (non-clinical). "
            "Return ONLY a JSON object with keys: carbs_g (number), protein_g (number), fat_g (number), "
            "absorption_speed ('fast', 'medium', or 'slow'), confidence (0.0 to 1.0), rationale (short string)."
        )
        usr_p = f"Estimate macronutrients for this dietary log entry: {meal_note!r}"
        obj, model_used, dt = self.generate_json(sys_p, usr_p)
        speed_raw = str(obj.get("absorption_speed", "medium")).strip().lower()
        speed: AbsorptionSpeed = speed_raw if speed_raw in {"fast", "medium", "slow"} else "medium"  # type: ignore[assignment]
        return StructuredMealEstimate(
            raw_note=meal_note,
            carbs_g=round(_clamp_finite(obj.get("carbs_g"), 0.0, 400.0, 0.0), 1),
            protein_g=round(_clamp_finite(obj.get("protein_g"), 0.0, 250.0, 0.0), 1),
            fat_g=round(_clamp_finite(obj.get("fat_g"), 0.0, 250.0, 0.0), 1),
            absorption_speed=speed,
            confidence=round(_clamp_finite(obj.get("confidence"), 0.0, 1.0, 0.5), 3),
            rationale=str(obj.get("rationale", ""))[:300],
            model_used=model_used,
            elapsed_seconds=round(dt, 3),
        )

    def triage_device_issue_note(self, issue_note: str) -> DeviceIssueTriage:
        sys_p = (
            "You classify diabetes clinical-trial device issue logs into simulation fault categories "
            "for offline research only. Return ONLY JSON with keys: "
            "category (one of: 'infusion_set_occlusion', 'pisa_sensor_compression', "
            "'sensor_dropout_or_warmup', 'adhesive_or_site_skin', 'pump_hardware_or_cartridge', 'other'), "
            "severity ('low', 'moderate', or 'high'), confidence (0.0 to 1.0), rationale (short string)."
        )
        usr_p = f"Classify this clinical trial device issue report: {issue_note!r}"
        obj, model_used, dt = self.generate_json(sys_p, usr_p)
        cat_raw = str(obj.get("category", "other")).strip().lower()
        cat: DeviceIssueCategory = cat_raw if cat_raw in ALLOWED_DEVICE_CATEGORIES else "other"  # type: ignore[assignment]
        sev_raw = str(obj.get("severity", "moderate")).strip().lower()
        sev: Literal["low", "moderate", "high"] = sev_raw if sev_raw in {"low", "moderate", "high"} else "moderate"  # type: ignore[assignment]
        sim_map = {
            "infusion_set_occlusion": "pump_occlusion_underdelivery",
            "pisa_sensor_compression": "compression_pisa_dip",
            "sensor_dropout_or_warmup": "cgm_dropout_locf",
            "adhesive_or_site_skin": "sensor_drift_or_early_termination",
            "pump_hardware_or_cartridge": "pump_interruption",
            "other": "none",
        }
        return DeviceIssueTriage(
            raw_note=issue_note,
            category=cat,
            recommended_simulator_stress_event=sim_map[cat],
            severity=sev,
            confidence=round(_clamp_finite(obj.get("confidence"), 0.0, 1.0, 0.5), 3),
            rationale=str(obj.get("rationale", ""))[:300],
            model_used=model_used,
            elapsed_seconds=round(dt, 3),
        )

    def audit_episode_with_medgemma(self, telemetry_metrics: Dict[str, Any]) -> GroundedEpisodeAudit:
        sys_p = (
            "Je bent een wetenschappelijke audit-assistent voor preklinisch diabetes-simulatieonderzoek "
            "(geen medisch advies, nooit doseringsadvies). Gebruik UITSLUITEND de exacte getallen uit de JSON. "
            "Geef ALLEEN JSON terug met sleutels: summary_nl (beknopte Nederlandse analyse van 2-3 zinnen) "
            "en key_risks (lijst van maximaal 3 korte strings)."
        )
        usr_p = f"Analyseer deze geverifieerde simulatie-/validatiemetrieken:\n{json.dumps(telemetry_metrics, indent=2)}"
        obj, model_used, dt = self.generate_json(sys_p, usr_p, max_tokens=600)
        summary_nl = str(obj.get("summary_nl", "")).strip()
        raw_risks = obj.get("key_risks")
        risks = [str(r) for r in raw_risks[:5]] if isinstance(raw_risks, list) else []
        combined_txt = summary_nl + " " + " ".join(risks)
        ungrounded = verify_numerical_grounding(combined_txt, telemetry_metrics)
        return GroundedEpisodeAudit(
            summary_nl=summary_nl,
            key_risks=risks,
            ungrounded_numbers=ungrounded,
            is_numerically_grounded=len(ungrounded) == 0,
            model_used=model_used,
            elapsed_seconds=round(dt, 3),
        )

    def analyze_meal_photo(self, image_path: Union[str, Path]) -> MealPhotoVisionEstimate:
        """Estimate dish composition, kcal, macronutrients, and Hovorka gut time constant from a meal photo."""
        p = Path(image_path)
        if not p.is_file():
            raise FileNotFoundError(f"Meal image does not exist: {p}")
        b64_img = base64.b64encode(p.read_bytes()).decode("ascii")
        sys_p = (
            "You are a multimodal clinical nutrition researcher analyzing Type 1 Diabetes meal photographs "
            "strictly for offline digital-twin simulation (non-clinical). Return ONLY JSON with keys: "
            "detected_dish (short string), calories_kcal (number), carbs_g (number), protein_g (number), "
            "fat_g (number), absorption_speed ('fast', 'medium', or 'slow'), confidence (0.0 to 1.0)."
        )
        usr_p = "Inspect this meal photograph and estimate total plate calories, carbohydrates, protein, fat, and glycemic absorption speed."
        obj, model_used, dt = self.generate_json(sys_p, usr_p, images_b64=[b64_img], max_tokens=450)
        speed_raw = str(obj.get("absorption_speed", "medium")).strip().lower()
        speed: AbsorptionSpeed = speed_raw if speed_raw in {"fast", "medium", "slow"} else "medium"  # type: ignore[assignment]
        fat_g = round(_clamp_finite(obj.get("fat_g"), 0.0, 250.0, 0.0), 1)
        prot_g = round(_clamp_finite(obj.get("protein_g"), 0.0, 250.0, 0.0), 1)
        base_tau = 28.0 if speed == "fast" else (42.0 if speed == "medium" else 60.0)
        # High fat/protein delays gastric emptying (Warsaw / Hovorka tau_G modulation in [25, 85] min)
        tau_g = _clamp_finite(base_tau + 0.45 * fat_g + 0.20 * prot_g, 25.0, 85.0, 42.0)
        return MealPhotoVisionEstimate(
            image_path=str(p),
            detected_dish=str(obj.get("detected_dish", "unknown"))[:160],
            calories_kcal=round(_clamp_finite(obj.get("calories_kcal"), 0.0, 3500.0, 0.0), 1),
            carbs_g=round(_clamp_finite(obj.get("carbs_g"), 0.0, 400.0, 0.0), 1),
            protein_g=prot_g,
            fat_g=fat_g,
            absorption_speed=speed,
            suggested_tau_carb_min=round(tau_g, 1),
            confidence=round(_clamp_finite(obj.get("confidence"), 0.0, 1.0, 0.5), 3),
            model_used=model_used,
            elapsed_seconds=round(dt, 3),
        )
