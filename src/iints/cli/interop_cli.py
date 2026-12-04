"""CLI Subcommands (`iints interop ...`) for External Simulators & AID Ecosystem Couplings.

Exposes:
- `iints interop list-couplings`: Inspect availability of `simglucose` (UVA/Padova 30-VP),
  OpenAPS `oref0`/`oref1` JSON wire bridge, Nightscout/`CGMSim`, `Gymnasium`, and `ReplayTwin`.
- `iints interop uva-padova-cohort`: List the 30 Dalla Man 2008 virtual patients (`child`,
  `adolescent`, `adult`) with steady-state basal, CR, CF, TDI, and body weight.
- `iints interop oref-enact`: Process standard OpenAPS `glucose.json` + `profile.json` +
  `iob.json` + `meal.json` -> `enact/suggested.json` (with optional `--v2-guard`).
- `iints interop nightscout-convert`: Convert Nightscout/`CGMSim` `entries.json` +
  `treatments.json` into a standardized 5-min `IINTS` CSV.
- `iints interop gym-smoke`: Run a deterministic closed-loop `Gymnasium` rollout across
  `simglucose`, `hovorka`, or `bergman`.
- `iints interop replay-twin`: Calibrate a zero-leakage Hovorka digital twin on `t < split`
  and counterfactually replay held-out clinical rows (`t >= split`).

Safety Boundary: `clinical_use = False`, `medical_device = False`. Pre-clinical research only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from typing_extensions import Annotated

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
import typer

from iints.core.algorithms.whitebox_aid_pump import TrajectoryImpulsePumpAlgorithm
from iints.forecasting.sdk_bridge import SimulatorV2PredictorBridge
from iints.interop import (
    CalibratedClinicalReplayTwin,
    IINTSClosedLoopGymEnv,
    compute_openaps_oref1_suggested,
    list_external_couplings,
    list_uva_padova_patients,
    nightscout_to_dataframe,
    parse_openaps_inputs,
)

app = typer.Typer(
    name="interop",
    help="External diabetes simulator (UVA/Padova simglucose, Gymnasium) & AID (OpenAPS oref1, Nightscout/CGMSim, ReplayTwin) couplings.",
    no_args_is_help=True,
)


@app.command("list-couplings")
def cmd_list_couplings(
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output")] = False,
) -> None:
    """List external diabetes simulator and open-source AID ecosystem couplings."""
    couplings = list_external_couplings()
    payload = {
        "couplings": couplings,
        "clinical_use": False,
        "medical_device": False,
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return
    console = Console()
    table = Table(title="IINTS External Simulator & AID Ecosystem Couplings")
    table.add_column("Coupling ID", style="cyan")
    table.add_column("Ecosystem")
    table.add_column("Available")
    table.add_column("Protocol / Interface")
    for item in couplings:
        avail_str = "[green]yes[/green]" if item["available"] else "[yellow]optional[/yellow]"
        table.add_row(str(item["coupling_id"]), str(item["ecosystem"]), avail_str, str(item["protocol"]))
    console.print(table)


@app.command("uva-padova-cohort")
def cmd_uva_padova_cohort(
    age_group: Annotated[
        Optional[str],
        typer.Option("--age-group", help="Optional filter: child, adolescent, or adult"),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output")] = False,
) -> None:
    """Inspect the 30 UVA/Padova (`simglucose`) virtual patients and steady-state parameters."""
    if age_group is not None and age_group not in {"child", "adolescent", "adult"}:
        typer.echo("Error: --age-group must be one of: child, adolescent, adult", err=True)
        raise typer.Exit(code=1)
    records = list_uva_padova_patients(age_group=age_group)  # type: ignore[arg-type]
    payload = {
        "count": len(records),
        "age_group": age_group or "all",
        "patients": [r.to_dict() for r in records],
        "clinical_use": False,
        "medical_device": False,
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return
    console = Console()
    table = Table(title=f"UVA/Padova (simglucose) Cohort (N={len(records)})")
    table.add_column("Patient", style="cyan")
    table.add_column("Group")
    table.add_column("Age (y)", justify="right")
    table.add_column("BW (kg)", justify="right")
    table.add_column("Basal (U/h)", justify="right")
    table.add_column("TDI (U/d)", justify="right")
    table.add_column("CR (g/U)", justify="right")
    table.add_column("CF (mg/dL/U)", justify="right")
    for r in records:
        table.add_row(
            r.patient_name,
            r.age_group,
            f"{r.age_years:.0f}",
            f"{r.body_weight_kg:.1f}",
            f"{r.basal_rate_u_per_hr:.3f}",
            f"{r.tdi_units_per_day:.1f}",
            f"{r.quest_cr_g_per_u:.1f}",
            f"{r.quest_cf_mgdl_per_u:.2f}",
        )
    console.print(table)


@app.command("oref-enact")
def cmd_oref_enact(
    glucose: Annotated[Path, typer.Option("--glucose", help="Path to OpenAPS glucose.json")],
    profile: Annotated[Path, typer.Option("--profile", help="Path to OpenAPS profile.json")],
    iob: Annotated[Optional[Path], typer.Option("--iob", help="Optional path to OpenAPS iob.json")] = None,
    meal: Annotated[Optional[Path], typer.Option("--meal", help="Optional path to OpenAPS meal.json")] = None,
    current_temp: Annotated[
        Optional[Path],
        typer.Option("--current-temp", help="Optional path to OpenAPS currenttemp.json"),
    ] = None,
    v2_guard: Annotated[
        bool,
        typer.Option("--v2-guard/--no-v2-guard", help="Enable 3,196 B IINTS v2 physics-gated PISA & UAM guard"),
    ] = True,
    post_pisa_steps: Annotated[
        int,
        typer.Option("--post-pisa-steps", help="Recent post-PISA quarantine ticks remaining"),
    ] = 0,
    output: Annotated[
        Optional[Path],
        typer.Option("--output", help="Optional path to write enact/suggested.json"),
    ] = None,
) -> None:
    """Compute OpenAPS `oref1` `enact/suggested.json` with optional `IINTS v2` safety arbitration."""
    glucose_entries = json.loads(glucose.read_text(encoding="utf-8"))
    if isinstance(glucose_entries, dict) and "entries" in glucose_entries:
        glucose_entries = glucose_entries["entries"]
    profile_obj = json.loads(profile.read_text(encoding="utf-8"))
    iob_entries = json.loads(iob.read_text(encoding="utf-8")) if iob and iob.is_file() else None
    if isinstance(iob_entries, dict):
        iob_entries = [iob_entries]
    meal_obj = json.loads(meal.read_text(encoding="utf-8")) if meal and meal.is_file() else None
    temp_obj = json.loads(current_temp.read_text(encoding="utf-8")) if current_temp and current_temp.is_file() else None

    v2_payload: Optional[Dict[str, Any]] = None
    if v2_guard:
        st = parse_openaps_inputs(
            glucose_entries,
            profile_obj,
            iob_entries=iob_entries,
            meal_data=meal_obj,
            current_temp=temp_obj,
        )
        bridge = SimulatorV2PredictorBridge(online_adaptation=False, prediction_mode="median")
        win12 = st["cgm_window_12"]
        rows: List[List[float]] = []
        for idx, g_val in enumerate(win12):
            prev_g = win12[idx - 1] if idx > 0 else g_val
            rows.append(
                [
                    float(g_val),
                    max(0.0, float(st["iob_u"])),
                    max(0.0, float(st["cob_g"])),
                    float(st["isf"]),
                    float(st["icr"]),
                    float(st["current_basal"]),
                    (float(g_val) - float(prev_g)) / 5.0,
                ]
            )
        v2_payload = bridge.predict_trajectory(np.asarray([rows], dtype=np.float64))

    suggested = compute_openaps_oref1_suggested(
        glucose_entries,
        profile_obj,
        iob_entries=iob_entries,
        meal_data=meal_obj,
        current_temp=temp_obj,
        v2_forecast=v2_payload,
        v2_guard_enabled=v2_guard,
        post_pisa_recent_steps=post_pisa_steps,
    )
    rendered = json.dumps(suggested, indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    typer.echo(rendered)


@app.command("nightscout-convert")
def cmd_nightscout_convert(
    entries: Annotated[Path, typer.Option("--entries", help="Path to Nightscout/CGMSim entries.json")],
    output_csv: Annotated[Path, typer.Option("--output-csv", help="Destination CSV path")],
    treatments: Annotated[
        Optional[Path],
        typer.Option("--treatments", help="Optional path to treatments.json"),
    ] = None,
    default_basal: Annotated[float, typer.Option("--default-basal", help="Default basal U/hr")] = 0.85,
) -> None:
    """Convert Nightscout / `CGMSim` JSON files into a standardized 5-min `IINTS` CSV."""
    ent_raw = json.loads(entries.read_text(encoding="utf-8"))
    if isinstance(ent_raw, dict) and "entries" in ent_raw:
        ent_raw = ent_raw["entries"]
    trt_raw = json.loads(treatments.read_text(encoding="utf-8")) if treatments and treatments.is_file() else None
    if isinstance(trt_raw, dict) and "treatments" in trt_raw:
        trt_raw = trt_raw["treatments"]
    df = nightscout_to_dataframe(ent_raw, trt_raw, default_basal_u_hr=default_basal)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    typer.echo(
        json.dumps(
            {
                "output_csv": str(output_csv),
                "rows": int(len(df)),
                "columns": list(df.columns),
                "clinical_use": False,
            },
            indent=2,
        )
    )


@app.command("gym-smoke")
def cmd_gym_smoke(
    backend: Annotated[str, typer.Option("--backend", help="simglucose, hovorka, or bergman")] = "simglucose",
    patient_id: Annotated[str, typer.Option("--patient-id", help="UVA/Padova patient_id")] = "adult#001",
    steps: Annotated[int, typer.Option("--steps", help="Number of 5-min steps")] = 24,
    seed: Annotated[int, typer.Option("--seed", help="Random seed")] = 42,
) -> None:
    """Run a deterministic closed-loop `Gymnasium` step rollout and print JSON telemetry."""
    env = IINTSClosedLoopGymEnv(
        patient_backend=backend,  # type: ignore[arg-type]
        patient_id=patient_id,
        include_v2_forecast=True,
        seed=seed,
    )
    obs, info = env.reset(seed=seed)
    total_reward = 0.0
    bgs: List[float] = [float(info["true_glucose_mgdl"])]
    for _ in range(max(1, steps)):
        obs, reward, term, trunc, info = env.step(np.array([1.0], dtype=np.float32))
        total_reward += float(reward)
        bgs.append(float(info["true_glucose_mgdl"]))
        if term or trunc:
            break
    typer.echo(
        json.dumps(
            {
                "backend": backend,
                "patient_id": patient_id,
                "steps_executed": len(bgs) - 1,
                "obs_dim": int(obs.shape[0]),
                "mean_true_bg_mgdl": round(float(np.mean(bgs)), 2),
                "total_reward": round(total_reward, 3),
                "clinical_use": False,
                "medical_device": False,
            },
            indent=2,
        )
    )


@app.command("replay-twin")
def cmd_replay_twin(
    csv_path: Annotated[Path, typer.Option("--csv", help="5-min clinical CSV (glucose, bolus, basal, carbs)")],
    subject_id: Annotated[str, typer.Option("--subject-id", help="Subject identifier")] = "subject_01",
    split_fraction: Annotated[float, typer.Option("--split-fraction", help="Causal train split fraction")] = 0.7,
    v2_mode: Annotated[str, typer.Option("--v2-mode", help="none, median, or risk_aware")] = "risk_aware",
    output_json: Annotated[Optional[Path], typer.Option("--output-json", help="Optional JSON output path")] = None,
) -> None:
    """Calibrate a causal digital twin on `t < split` and replay held-out clinical rows (`t >= split`)."""
    df = pd.read_csv(csv_path)
    split_idx = max(72, min(len(df) - 36, int(round(len(df) * split_fraction))))
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    replay_df = df.iloc[split_idx : min(len(df), split_idx + 288)].reset_index(drop=True)

    twin = CalibratedClinicalReplayTwin(subject_id=subject_id, cohort="cli_replay")
    cal_summary = twin.fit_from_clinical_dataframe(train_df)

    ctrl = TrajectoryImpulsePumpAlgorithm(
        {
            "basal_rate_u_per_hr": cal_summary.basal_rate_u_per_hr,
            "isf": cal_summary.estimated_isf_mgdl_per_u,
            "icr": cal_summary.estimated_icr_g_per_u,
        }
    )
    pred = (
        None
        if v2_mode == "none"
        else SimulatorV2PredictorBridge(online_adaptation=True, prediction_mode=v2_mode)
    )
    rep = twin.replay_heldout_window(replay_df, controller=ctrl, predictor=pred)
    out_payload = {
        "calibration": cal_summary.to_dict(),
        "replay_steps": rep["n_steps"],
        "counterfactual_metrics": rep["counterfactual_metrics"],
        "historical_reference_metrics": rep["historical_reference_metrics"],
        "zero_leakage_verified": rep["zero_leakage_verified"],
        "clinical_use": False,
        "medical_device": False,
    }
    rendered = json.dumps(out_payload, indent=2)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(rendered, encoding="utf-8")
    typer.echo(rendered)
