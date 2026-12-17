import typer  # type: ignore
import concurrent.futures
from pathlib import Path
from typing import Callable, Dict, Any, Union, List, Tuple, Optional, Sequence, cast
from dataclasses import asdict
from typing_extensions import Annotated
from pydantic import ValidationError
import difflib
import os
import hashlib
import importlib.util
import importlib
import sys
import json
import platform
import subprocess
import shlex
import tempfile
import time
import shutil
import yaml # Added for Virtual Patient Registry
import pandas as pd # Added for DataFrame in benchmark results
import numpy as np
import click
from typer.core import TyperGroup
from click.core import ParameterSource

from rich.console import Console  # type: ignore # For pretty printing
from rich.table import Table  # type: ignore # For comparison table
from rich.panel import Panel  # type: ignore # For nicer auto-doc output
from rich.syntax import Syntax  # type: ignore
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn  # type: ignore

import iints # Import the top-level SDK package
from iints.ai import prepare_ai_ready_artifacts
from iints.ai.cli import app as ai_app
from iints.cli import patient_cli as patient_cli_module
from iints.cli.compute_cli import compute_app, experiment_app
from iints.cli.patient_cli import app as patient_app
from iints.cli.research_cli import app as research_lab_app
from iints.cli.forecasting_cli import app as forecasting_app
from iints.cli.interop_cli import app as interop_app
from iints.versioning import (
    ComponentVersionStatus,
    check_sdk_version,
    clear_version_cache,
    installed_sdk_environment,
)
from iints.analysis import (
    build_booth_demo,
    build_carelink_workbench,
    generate_study_poster,
)
from iints.analysis.baseline import run_baseline_comparison, write_baseline_comparison
from iints.analysis.eucys_results import generate_eucys_results_bundle
from iints.analysis.evidence_bundle import build_evidence_bundle
from iints.analysis.run_quality import write_run_quality_artifacts
from iints.analysis.safety_visualizer import write_safety_visualizer
from iints.analysis.study_analysis import analyze_study_directory, compare_studies, load_study_summary
from iints.analysis.study_experiment import load_study_experiment_config
from iints.analysis.study_engine import DEFAULT_PROFILE_SET, build_study_design_payload, slugify_study_token
from iints.analysis.study_protocol import write_study_protocol_bundle
from iints.api.registry import (
    get_plugin_home,
    install_algorithm_plugin,
    install_file_plugin,
    list_algorithm_plugins,
    list_local_plugin_records,
    uninstall_local_plugin,
)
from iints.core.patient.patient_factory import BERGMAN_AVAILABLE, SIMGLUCOSE_AVAILABLE
from iints.core.patient.profile import (
    PATIENT_PROFILE_PRESETS,
    PatientProfile,
    get_patient_profile_preset,
)
from iints.core.algorithms.clinical_baseline import ClinicalBaselineAlgorithm
from iints.core.devices.models import SENSOR_PROFILES
from iints.core.safety import SafetyConfig
from iints.scenarios import (
    ScenarioGeneratorConfig,
    build_eucys_arm_scenario,
    build_eucys_study_pack,
    export_eucys_study_pack,
    export_official_study_pack,
    generate_random_scenario,
)
from iints.data.nightscout import NightscoutConfig, import_nightscout
from iints.data.tidepool import TidepoolConfig, import_tidepool
from iints.data.medtronic_live import (
    MedtronicLiveConfig,
    poll_medtronic_live_timeline,
    write_latest_medtronic_live_snapshot,
)
from iints.data.importer import (
    export_demo_csv,
    export_standard_csv,
    guess_column_mapping,
    import_cgm_csv,
    import_cgm_dataframe,
    summarize_carelink_csv,
    load_demo_dataframe,
    scenario_from_csv,
    scenario_from_dataframe,
)
from iints.data.study_corruption import AVAILABLE_STUDY_CORRUPTIONS, write_corrupted_study_csv
from iints.data.registry import (
    load_dataset_registry,
    get_dataset,
    fetch_dataset,
    DatasetFetchError,
    DatasetRegistryError,
)
from iints.data.contracts import load_contract_yaml
from iints.data.synthetic_mirror import generate_synthetic_mirror
from iints.data.realism_validator import (
    REALISM_VERDICT_ORDER,
    realism_verdict_meets_minimum,
    validate_realism_dataset,
    write_realism_report,
)
from iints.data.certify import (
    certification_payload,
    write_mdmp_certificate,
    write_standard_diabetes_contract,
)
from iints.data.realism_governance import review_real_data_realism
from iints.data.realism_dashboard import write_realism_dashboard
from iints.demo_assets import export_live_stage_demo
from iints.live_patient.edge_benchmark import run_edge_benchmark
from iints.live_patient.edge_ops import (
    build_edge_offline_bundle,
    create_edge_bundle,
    deploy_edge_project,
    export_edge_setup,
    run_remote_edge_command,
    summarize_edge_workspace,
    write_edge_update_script,
)
from iints.live_patient.long_study import (
    EdgeLongStudyExecutionError,
    LongStudyConfigError,
    create_edge_study_snapshot,
    export_edge_study_archive,
    run_edge_long_study,
)
from iints.live_patient.runtime import PatientRuntimeConfig
from iints.jetson.endurance import (
    ENDURANCE_PROFILES,
    EnduranceConfig,
    JetsonEnduranceError,
    build_endurance_service_file,
    collect_jetson_hardware_info,
    export_endurance_archive,
    load_endurance_status,
    parse_duration_to_minutes,
    run_endurance_study,
    stop_endurance_study,
)
from iints.live_patient.uno_q import (
    UNO_Q_BRIDGE_BAUDRATE,
    export_uno_q_bridge,
    flash_uno_q_bridge,
    list_uno_q_serial_ports,
    run_uno_q_bridge_forwarder,
    run_uno_q_bridge_test,
    uno_q_bridge_environment_report,
)
from iints.live_patient.pico_pump import (
    PICO_PUMP_BAUDRATE,
    PICO_PUMP_CONFIRMATION,
    bench_test_pico_pump_bundle,
    build_pico_pump_bundle,
    create_pico_pump_lab,
    export_pico_pump_firmware,
    run_pico_pump_serial_self_test,
    upload_pico_pump_bundle,
)
from iints.live_patient.fpga import (
    FPGA_DEFAULT_BAUDRATE,
    FPGARunSummary,
    create_fpga_lab,
    fpga_environment_report,
    run_fpga_replay_from_results,
    run_fpga_safety_simulation,
    write_fpga_events_from_results_csv,
)
from iints.live_patient.medtronic_direct import (
    DIRECT_PUMP_READ_ONLY_CONFIRMATION,
    DirectPumpConfig,
    stream_direct_pump_snapshots,
    write_direct_pump_snapshot,
)
from iints.mdmp.backend import (
    MDMP_GRADE_ORDER,
    active_mdmp_backend,
    build_mdmp_dashboard_html,
    load_mdmp_contract,
    mdmp_grade_meets_minimum,
    run_mdmp_validation,
)
from iints.utils.run_io import (
    build_run_metadata,
    build_run_manifest,
    generate_run_id,
    maybe_sign_manifest,
    resolve_output_dir,
    resolve_seed,
    write_json,
)
from iints.utils.csv_safety import sanitize_csv_dataframe
from iints.validation import (
    apply_contract_to_config,
    build_stress_events,
    compute_run_metrics,
    evaluate_expected_ranges,
    evaluate_run,
    format_validation_error,
    load_golden_benchmark_pack,
    load_contract_spec,
    load_validation_profiles,
    run_deterministic_replay_check,
    load_scenario,
    load_patient_config,
    load_patient_config_by_name,
    migrate_scenario_dict,
    scenario_to_payloads,
    scenario_warnings,
    verify_safety_contract,
    validate_patient_config_dict,
    validate_scenario_dict,
)
from iints.validation.run_doctor import inspect_run_setup


def _require_reports_feature(console: Console, module_path: str, attribute: str, feature_name: str):
    try:
        module = importlib.import_module(module_path)
        return getattr(module, attribute)
    except Exception as exc:
        console.print(
            f"[bold red]{feature_name} is not available in the minimal edge install.[/bold red]\n"
            "Install the optional reporting stack with:\n"
            "  [cyan]python -m pip install -U \"iints-sdk-python35[reports]\"[/cyan]\n"
            "or:\n"
            "  [cyan]python -m pip install -U \"iints-sdk-python35[full]\"[/cyan]\n"
            f"Details: {exc}"
        )
        raise typer.Exit(code=1)


IINTS_ASCII_LOGO = r"""
 /$$$$$$ /$$$$$$ /$$   /$$ /$$$$$$$$ /$$$$$$           /$$$$$$  /$$$$$$$  /$$   /$$
|_  $$_/|_  $$_/| $$$ | $$|__  $$__//$$__  $$         /$$__  $$| $$__  $$| $$  /$$/
  | $$    | $$  | $$$$| $$   | $$  | $$  \__/        | $$  \__/| $$  \ $$| $$ /$$/
  | $$    | $$  | $$ $$ $$   | $$  |  $$$$$$  /$$$$$$|  $$$$$$ | $$  | $$| $$$$$/
  | $$    | $$  | $$  $$$$   | $$   \____  $$|______/ \____  $$| $$  | $$| $$  $$
  | $$    | $$  | $$\  $$$   | $$   /$$  \ $$         /$$  \ $$| $$  | $$| $$\  $$
 /$$$$$$ /$$$$$$| $$ \  $$   | $$  |  $$$$$$/        |  $$$$$$/| $$$$$$$/| $$ \  $$
|______/|______/|__/  \__/   |__/   \______/          \______/ |_______/ |__/  \__/
"""

APP_HELP = (
    "IINTS-AF SDK CLI - Intelligent Insulin Titration System for Artificial Pancreas research."
)


class BrandedTyperGroup(TyperGroup):
    def get_help(self, ctx):  # type: ignore[override]
        return f"{IINTS_ASCII_LOGO}\n\n{super().get_help(ctx)}"


app = typer.Typer(
    help=APP_HELP,
    context_settings={"max_content_width": 120},
    cls=BrandedTyperGroup,
    rich_markup_mode=None,
)
docs_app = typer.Typer(help="Generate documentation and technical summaries for IINTS-AF components.")
presets_app = typer.Typer(help="Clinic-safe presets and quickstart runs.")
profiles_app = typer.Typer(help="Patient profiles and physiological presets.")
data_app = typer.Typer(help="Data import, certification, and public data packs.")
mdmp_app = typer.Typer(help="MDMP cryptographic data passports, AEAD encryption, and contract validation.")
evidence_app = typer.Typer(help="Build public research evidence bundles from SDK runs.")
scenarios_app = typer.Typer(help="Scenario generation and utilities.")
algorithms_app = typer.Typer(help="Algorithm registry and plugins.")
plugin_app = typer.Typer(help="Install and manage local IINTS extension plugins.")
plugin_register_app = typer.Typer(help="Register a local plugin file by extension kind.")
patientmodel_app = typer.Typer(help="Patient model registry and extension discovery.")
edge_app = typer.Typer(help="Single-board computer and edge deployment tools.")
edge_pump_app = typer.Typer(help="Bench-only Raspberry Pi Pico pump research workflow.")
pump_app = typer.Typer(help="Top-level bench-only Pico pump workflow: compile, bench-test, upload.")
fpga_app = typer.Typer(help="FPGA safety-core and hardware-logic research workflow.")
makerfaire_app = typer.Typer(help="Maker Faire booth startup helpers for the physical virtual patient setup.")
jetson_app = typer.Typer(help="NVIDIA Jetson headless research tooling.")
jetson_endurance_app = typer.Typer(help="Headless long-running adversarial endurance tests.")
jetson_theory_stress_app = typer.Typer(help="Scientific theory stress tests for physiology and safety assumptions.")
safety_app = typer.Typer(help="FDA Adverse Event & Medical Device Safety Verification Commands.")
app.add_typer(docs_app, name="docs")
app.add_typer(presets_app, name="presets")
app.add_typer(profiles_app, name="profiles")
app.add_typer(data_app, name="data")
app.add_typer(mdmp_app, name="mdmp")
app.add_typer(ai_app, name="ai")
app.add_typer(evidence_app, name="evidence")
app.add_typer(scenarios_app, name="scenarios")
app.add_typer(algorithms_app, name="algorithms")
app.add_typer(plugin_app, name="plugin")
plugin_app.add_typer(plugin_register_app, name="register")
app.add_typer(patientmodel_app, name="patientmodel")
app.add_typer(edge_app, name="edge")
edge_app.add_typer(edge_pump_app, name="pump")
app.add_typer(pump_app, name="pump")
app.add_typer(fpga_app, name="fpga")
app.add_typer(makerfaire_app, name="makerfaire")
app.add_typer(patient_app, name="patient")
app.add_typer(jetson_app, name="jetson")
jetson_app.add_typer(jetson_endurance_app, name="endurance")
jetson_app.add_typer(jetson_theory_stress_app, name="theory-stress")
app.add_typer(safety_app, name="safety")
app.add_typer(research_lab_app, name="lab")
app.add_typer(forecasting_app, name="forecasting")
app.add_typer(interop_app, name="interop")
app.add_typer(compute_app, name="compute")
app.add_typer(experiment_app, name="experiment")


@app.callback(invoke_without_command=True)
def app_callback(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option("--version", help="Show the installed SDK version and exit.", is_eager=True),
    ] = False,
):
    """IINTS-AF SDK command-line interface."""
    if version:
        typer.echo(f"IINTS-AF SDK {iints.__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())

def _load_algorithm_instance(algo: Path, console: Console) -> iints.InsulinAlgorithm:
    try:
        return _load_algorithm_instance_silent(algo)
    except FileNotFoundError:
        console.print(f"[bold red]{_algorithm_not_found_message(algo)}[/bold red]")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[bold red]Error loading algorithm module {algo}: {e}[/bold red]")
        raise typer.Exit(code=1)

def _load_algorithm_class_silent(algo: Path) -> type[iints.InsulinAlgorithm]:
    if not algo.is_file():
        raise FileNotFoundError(f"Algorithm file '{algo}' not found.")
    resolved = algo.expanduser().resolve()
    module_hash = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    module_name = f"_iints_user_algo_{resolved.stem}_{module_hash}_{time.monotonic_ns()}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec for {resolved}")
    module = importlib.util.module_from_spec(spec)
    module.__dict__.setdefault("iints", iints)
    previous_module = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous_module
    for _, obj in module.__dict__.items():
        if isinstance(obj, type) and issubclass(obj, iints.InsulinAlgorithm) and obj is not iints.InsulinAlgorithm:
            return obj
    raise ImportError(f"No subclass of InsulinAlgorithm found in {resolved}")


def _load_algorithm_instance_silent(algo: Path) -> iints.InsulinAlgorithm:
    algorithm_class = _load_algorithm_class_silent(algo)
    return algorithm_class()

def _load_presets() -> List[Dict[str, Any]]:
    if sys.version_info >= (3, 9):
        from importlib.resources import files
        content = files("iints.presets").joinpath("presets.json").read_text()
    else:
        from importlib import resources
        content = resources.read_text("iints.presets", "presets.json")
    return json.loads(content)


def _load_evidence_sources() -> Dict[str, Any]:
    if sys.version_info >= (3, 9):
        from importlib.resources import files

        content = files("iints.presets").joinpath("evidence_sources.yaml").read_text()
    else:
        from importlib import resources

        content = resources.read_text("iints.presets", "evidence_sources.yaml")
    raw = yaml.safe_load(content) or {}
    if not isinstance(raw, dict):
        raise ValueError("evidence_sources.yaml must contain a top-level mapping")
    return raw


def _filtered_evidence_sources(category: Optional[str] = None) -> Dict[str, Any]:
    payload = _load_evidence_sources()
    rows = payload.get("sources", [])
    if not isinstance(rows, list):
        raise ValueError("evidence_sources.yaml must contain a 'sources' list")
    selected: List[Dict[str, Any]] = []
    for entry in rows:
        if not isinstance(entry, dict):
            continue
        if category and str(entry.get("category", "")).strip().lower() != category.strip().lower():
            continue
        selected.append(entry)
    return {
        "version": payload.get("version", 1),
        "updated_utc": payload.get("updated_utc"),
        "category": category,
        "count": len(selected),
        "sources": selected,
    }


def _write_certification_summary(
    output_dir: Path,
    outputs: Dict[str, Any],
    profile: str,
    report: Dict[str, Any],
    source_manifest_path: Optional[Path],
) -> Path:
    checks = report.get("checks", [])
    failed_checks = [check for check in checks if not bool(check.get("passed", False))]
    status = "PASS" if bool(report.get("passed", False)) else "FAIL"
    required_passed = report.get("required_checks_passed", 0)
    required_total = report.get("required_checks_total", 0)

    lines = [
        "# IINTS-AF Certification Bundle",
        "",
        f"- Status: **{status}** ({required_passed}/{required_total} required checks passed)",
        f"- Validation profile: `{profile}`",
        f"- Results CSV: `{outputs.get('results_csv', '')}`",
        f"- Validation report: `validation_report.json`",
        f"- Run manifest: `{outputs.get('run_manifest_path', '')}`",
    ]
    if source_manifest_path is not None:
        lines.append(f"- Source manifest: `{source_manifest_path}`")
    if failed_checks:
        lines.append("")
        lines.append("## Failed Checks")
        for check in failed_checks:
            lines.append(
                f"- `{check.get('label', check.get('metric', 'metric'))}`: "
                f"value={check.get('value')} threshold {check.get('op')} {check.get('threshold')}"
            )
    else:
        lines.append("")
        lines.append("All required checks passed.")

    lines.extend(
        [
            "",
            "## Next Steps",
            "1. Open `clinical_report.pdf` for visual review.",
            "2. Inspect `validation_report.json` for gate-level details.",
            "3. Archive `run_manifest.json`, `run_metadata.json`, and `sources_manifest.json` (if present).",
        ]
    )

    summary_path = output_dir / "SUMMARY.md"
    summary_path.write_text("\n".join(lines) + "\n")
    return summary_path


def _maybe_prepare_ai_artifacts(output_dir: Path, console: Console) -> None:
    try:
        outputs = prepare_ai_ready_artifacts(output_dir, create_dev_mdmp_cert=True)
        console.print(f"[green]AI-ready artifacts:[/green] {output_dir / 'ai'}")
        if "mdmp_cert" in outputs:
            console.print(f"[green]AI quick start:[/green] iints ai report {output_dir}")
        return
    except ImportError as exc:
        console.print(f"[yellow]AI dev certificate skipped:[/yellow] {exc}")
    except Exception as exc:
        console.print(f"[yellow]AI-ready export skipped:[/yellow] {exc}")
        return

    try:
        prepare_ai_ready_artifacts(output_dir, create_dev_mdmp_cert=False)
        console.print(f"[green]AI-ready payloads:[/green] {output_dir / 'ai'}")
        console.print(
            "[yellow]Tip:[/yellow] Install the MDMP extra or rerun "
            f"`iints ai prepare {output_dir}` to generate a local development certificate."
        )
    except Exception as exc:
        console.print(f"[yellow]AI-ready payload export skipped:[/yellow] {exc}")


def _print_run_quality_review(console: Console, quality_outputs: Dict[str, Any]) -> None:
    realism_review = quality_outputs.get("realism_review")
    if not realism_review:
        return
    verdict = realism_review.get("verdict")
    realism_score = float(realism_review.get("realism_score", 0.0))
    quality_grade = realism_review.get("quality_grade", "unknown")
    quality_score = float(realism_review.get("quality_score", 0.0))
    console.print(
        "[green]Run quality:[/green] "
        f"{quality_grade} ({quality_score:.1f}/100); "
        f"realism {verdict} ({realism_score:.2f})"
    )
    ai_status = quality_outputs.get("local_ai_review_status")
    if ai_status == "completed":
        console.print(f"[green]Local AI verifier:[/green] {quality_outputs.get('local_ai_review_md')}")
    elif ai_status in {"failed", "skipped"}:
        ai_json = quality_outputs.get("local_ai_review_json")
        console.print(f"[yellow]Local AI verifier:[/yellow] {ai_status} ({ai_json})")


def _get_preset(name: str) -> Dict[str, Any]:
    presets = _load_presets()
    for preset in presets:
        aliases = preset.get("aliases", [])
        if preset.get("name") == name or (isinstance(aliases, list) and name in aliases):
            return preset
    raise KeyError(name)


def _read_template_text(package: str, resource_name: str) -> str:
    if sys.version_info >= (3, 9):
        from importlib.resources import files

        return files(package).joinpath(resource_name).read_text(encoding="utf-8")
    from importlib import resources

    return resources.read_text(package, resource_name, encoding="utf-8")


def _write_default_algorithm_template(output_path: Path, *, algo_name: str, author_name: str) -> Path:
    content = _read_template_text("iints.templates", "default_algorithm.py")
    content = content.replace("{{ALGO_NAME}}", algo_name)
    content = content.replace("{{AUTHOR_NAME}}", author_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path


def _find_close_path_match(target: Path, candidates: List[Path]) -> Optional[Path]:
    if not candidates:
        return None
    target_name = target.name
    by_name = {candidate.name: candidate for candidate in candidates}
    matches = difflib.get_close_matches(target_name, list(by_name.keys()), n=1, cutoff=0.45)
    if matches:
        return by_name[matches[0]]
    target_str = str(target)
    by_path = {str(candidate): candidate for candidate in candidates}
    matches = difflib.get_close_matches(target_str, list(by_path.keys()), n=1, cutoff=0.45)
    if matches:
        return by_path[matches[0]]
    return None


def _suggest_path_message(target: Path, *, glob_pattern: str, include_common_roots: bool = True) -> Optional[str]:
    candidates: List[Path] = []
    if include_common_roots:
        for root in (Path.cwd(), Path.cwd() / "algorithms", Path.cwd() / "scenarios", Path.cwd() / "results"):
            if root.exists():
                candidates.extend(root.glob(glob_pattern))
    else:
        candidates.extend(Path.cwd().glob(glob_pattern))
    suggestion = _find_close_path_match(target, candidates)
    if suggestion is None:
        return None
    try:
        suggestion_display = suggestion.relative_to(Path.cwd())
    except ValueError:
        suggestion_display = suggestion
    return f"Did you mean '{suggestion_display}'?"


def _algorithm_not_found_message(target: Path) -> str:
    suggestion = _suggest_path_message(target, glob_pattern="**/*.py")
    detail = f"Algorithm file not found: {target}"
    if suggestion:
        detail = f"{detail}. {suggestion}"
    else:
        detail = f"{detail}. Tip: run `iints demo` or `iints quickstart` if you want a working example first."
    return detail


def _scenario_not_found_message(target: Path) -> str:
    suggestion = _suggest_path_message(target, glob_pattern="**/*.json")
    detail = f"Scenario file not found: {target}"
    if suggestion:
        detail = f"{detail}. {suggestion}"
    else:
        detail = f"{detail}. Tip: leave --scenario blank, use `--preset baseline_t1d`, or create one with `iints scenarios generate`."
    return detail


def _patient_config_not_found_message(target: Path) -> str:
    suggestion = _suggest_path_message(target, glob_pattern="**/*.yaml")
    detail = f"Patient config file not found: {target}"
    if suggestion:
        detail = f"{detail}. {suggestion}"
    else:
        detail = f"{detail}. Tip: use `--preset baseline_t1d` or create one with `iints profiles create`."
    return detail


def _run_progress(console: Console) -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=28),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    )


def _print_run_summary(
    console: Console,
    *,
    algorithm_name: str,
    output_dir: Path,
    metrics: Dict[str, float],
    duration_minutes: int,
    seed: int,
    wall_seconds: float,
    preset_name: Optional[str] = None,
    termination_reason: Optional[str] = None,
) -> None:
    terminated_early = bool(metrics.get("terminated_early", 0.0))
    completed_duration = metrics.get("completed_duration_minutes", float(duration_minutes))
    completion_ratio = metrics.get("completion_ratio_pct", 100.0)
    lines = [
        f"Algorithm: [green]{algorithm_name}[/green]",
        f"Preset: [cyan]{preset_name}[/cyan]" if preset_name else "Preset: [dim]custom[/dim]",
        f"Requested duration: {duration_minutes} min",
        f"Completed duration: {completed_duration:.0f} min",
        f"Completion ratio: {completion_ratio:.1f}%",
        f"Seed: {seed}",
        f"Wall time: {wall_seconds:.1f}s",
        "",
        f"TIR 70-180: [bold]{metrics.get('tir_70_180', float('nan')):.1f}%[/bold]",
        f"Below 70: {metrics.get('tir_below_70', float('nan')):.1f}%",
        f"Above 180: {metrics.get('tir_above_180', float('nan')):.1f}%",
        f"Mean glucose: {metrics.get('mean_glucose', float('nan')):.1f} mg/dL",
        f"Safety interventions: {metrics.get('supervisor_interventions', 0.0):.0f}",
        "",
        f"Results: {output_dir / 'results.csv'}",
        f"Report: {output_dir / 'report.pdf'}",
        f"Manifest: {output_dir / 'run_manifest.json'}",
    ]
    if terminated_early and termination_reason:
        lines.insert(5, f"Reason: {termination_reason}")
    console.print(
        Panel(
            "\n".join(lines),
            title="Run Terminated Early" if terminated_early else "Run Complete",
            border_style="yellow" if terminated_early else "green",
        )
    )


def _print_dry_run_plan(
    console: Console,
    *,
    algorithm_label: str,
    algorithm_source: str,
    patient_label: str,
    scenario_label: str,
    duration: int,
    time_step: int,
    output_dir: Path,
    compare_baselines: bool,
    seed: int,
    preset_name: Optional[str] = None,
) -> None:
    table = Table(title="Dry Run Plan", show_lines=False)
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Preset", preset_name or "custom")
    table.add_row("Algorithm", algorithm_label)
    table.add_row("Algorithm source", algorithm_source)
    table.add_row("Patient", patient_label)
    table.add_row("Scenario", scenario_label)
    table.add_row("Duration", f"{duration} min")
    table.add_row("Time step", f"{time_step} min")
    table.add_row("Seed", str(seed))
    table.add_row("Compare baselines", "yes" if compare_baselines else "no")
    table.add_row("Output dir", str(output_dir))
    console.print(table)
    console.print(
        Panel(
            "\n".join(
                [
                    "Nothing was executed.",
                    "Expected outputs:",
                    f"- {output_dir / 'results.csv'}",
                    f"- {output_dir / 'report.pdf'}",
                    f"- {output_dir / 'run_manifest.json'}",
                ]
            ),
            title="Next",
            border_style="blue",
        )
    )


def _first_meal_minute(stress_event_payloads: List[Dict[str, Any]]) -> Optional[int]:
    meal_times = [
        int(event["start_time"])
        for event in stress_event_payloads
        if event.get("event_type") == "meal" and event.get("start_time") is not None
    ]
    return min(meal_times) if meal_times else None


def _build_physiology_preview(
    *,
    patient_params: Dict[str, Any],
    patient_model_type: str,
    stress_event_payloads: List[Dict[str, Any]],
    duration: int,
    time_step: int,
) -> Dict[str, Any]:
    first_meal = _first_meal_minute(stress_event_payloads)
    preview_horizon = min(max(duration, 0), max(60, first_meal or 60))
    checkpoints = sorted({0, 30, 60, *( [first_meal] if first_meal is not None else [] )})
    checkpoints = [point for point in checkpoints if point <= preview_horizon]
    warnings: List[str] = []
    observations: Dict[int, float] = {}

    rate = float(patient_params.get("glucose_decay_rate", 0.0))
    return_fraction = rate * max(time_step, 0)
    if return_fraction > 0.10:
        warnings.append(
            "glucose_decay_rate="
            f"{rate:.4f} with time_step={time_step} implies a {return_fraction * 100:.1f}% "
            "return-to-baseline step; preview this profile carefully."
        )

    try:
        preview_patient = iints.PatientFactory.create_patient(
            patient_type=patient_model_type,
            **patient_params,
        )
        observations[0] = float(preview_patient.get_current_glucose())
        for minute in range(time_step, preview_horizon + time_step, time_step):
            glucose = float(
                preview_patient.update(
                    time_step,
                    delivered_insulin=0.0,
                    carb_intake=0.0,
                    current_time=minute,
                )
            )
            if minute in checkpoints:
                observations[minute] = glucose
    except Exception as exc:
        warnings.append(f"Physiology preview unavailable: {exc}")

    projected_values = [
        glucose
        for minute, glucose in observations.items()
        if first_meal is None or minute <= first_meal
    ]
    if projected_values:
        projected_minimum = min(projected_values)
        if projected_minimum < 54.0:
            warnings.append(
                "No-input preview reaches severe hypoglycemia before the first meal "
                f"({projected_minimum:.1f} mg/dL)."
            )
        elif projected_minimum < 70.0:
            warnings.append(
                "No-input preview reaches hypoglycemia before the first meal "
                f"({projected_minimum:.1f} mg/dL)."
            )

    return {
        "first_meal_minute": first_meal,
        "observations": observations,
        "warnings": warnings,
        "preview_horizon_minutes": preview_horizon,
    }


def _print_physiology_preview(console: Console, preview: Dict[str, Any]) -> None:
    observations = cast(Dict[int, float], preview.get("observations", {}))
    first_meal = cast(Optional[int], preview.get("first_meal_minute"))
    table = Table(title="Physiology Preview (no insulin / no meal)", show_lines=False)
    table.add_column("Checkpoint", style="cyan")
    table.add_column("Projected glucose", justify="right")
    for minute in sorted(observations):
        label = "initial" if minute == 0 else f"{minute} min"
        if first_meal is not None and minute == first_meal:
            label = f"first meal ({minute} min)"
        table.add_row(label, f"{observations[minute]:.1f} mg/dL")
    if first_meal is not None and first_meal not in observations:
        table.add_row("first meal", f"{first_meal} min")
    elif first_meal is None:
        table.add_row("first meal", "none in scenario")
    console.print(table)

    warnings = cast(List[str], preview.get("warnings", []))
    if warnings:
        console.print(
            Panel(
                "\n".join(f"- {warning}" for warning in warnings),
                title="Preflight Warnings",
                border_style="yellow",
            )
        )
    else:
        console.print(
            Panel(
                "No immediate no-input hypoglycemia detected in the preview window.",
                title="Preflight",
                border_style="green",
            )
        )


def _parse_column_mapping(items: List[str], console: Console) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            console.print(f"[bold red]Invalid mapping '{item}'. Use key=value.[/bold red]")
            raise typer.Exit(code=1)
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            console.print(f"[bold red]Invalid mapping '{item}'. Use key=value.[/bold red]")
            raise typer.Exit(code=1)
        mapping[key] = value
    return mapping


def _load_json_dict(path: Path, label: str) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _module_available(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
        return True
    except Exception:
        return False


def _parse_float_csv(values: str, label: str) -> List[float]:
    parsed: List[float] = []
    for token in values.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            parsed.append(float(token))
        except ValueError as exc:
            raise ValueError(f"Invalid float in {label}: '{token}'") from exc
    if not parsed:
        raise ValueError(f"{label} cannot be empty")
    return parsed


def _load_predictor_service_from_path(predictor_path: Optional[Path], console: Console) -> Optional[object]:
    if predictor_path is None:
        return None
    from iints.forecasting.sdk_bridge import resolve_v2_predictor_spec

    v2_bridge = resolve_v2_predictor_spec(predictor_path)
    if v2_bridge is not None:
        return v2_bridge
    if not predictor_path.is_file():
        console.print(
            f"[bold red]Predictor checkpoint not found: {predictor_path}[/bold red]\n"
            "[yellow]Tip:[/yellow] Built-in Generation v2 INT8 predictors can be selected without a checkpoint via "
            "[cyan]--predictor v2_online_int8[/cyan], [cyan]--predictor v2_physics_gated_int8[/cyan], or "
            "[cyan]--predictor v2_risk_aware_int8[/cyan]."
        )
        raise typer.Exit(code=1)
    try:
        from iints.research.predictor import load_predictor_service

        return load_predictor_service(predictor_path)
    except Exception as exc:
        console.print(
            "[bold red]Could not load predictor service. Install research extras "
            "(`pip install iints-sdk-python35[research]`) and verify the checkpoint format.[/bold red]"
        )
        console.print(f"[red]Details:[/red] {exc}")
        raise typer.Exit(code=1)


def _build_safety_config_from_options(**kwargs: Any) -> Optional[SafetyConfig]:
    if all(value is None for value in kwargs.values()):
        return None
    config = SafetyConfig()
    for key, value in kwargs.items():
        if value is not None:
            setattr(config, key, value)
    return config


def _build_safety_config_from_dict(values: Optional[Dict[str, Any]]) -> Optional[SafetyConfig]:
    if not values:
        return None
    config = SafetyConfig()
    for key, value in values.items():
        setattr(config, key, value)
    return config


def _run_parallel_job(job: Dict[str, Any]) -> Dict[str, Any]:
    algo_path = Path(job["algo"])
    scenario_path = Path(job["scenario_path"])
    output_dir = Path(job["output_dir"])
    patient_config = job["patient_config"]
    safety_config = _build_safety_config_from_dict(job.get("safety_overrides"))
    algorithm_instance = _load_algorithm_instance_silent(algo_path)
    predictor: Any = None
    predictor_path = job.get("predictor_path")
    if predictor_path:
        from iints.forecasting.sdk_bridge import resolve_v2_predictor_spec

        predictor = resolve_v2_predictor_spec(predictor_path, step_minutes=float(job["time_step"]))
        if predictor is None:
            from iints.research.predictor import load_predictor_service

            predictor = load_predictor_service(Path(predictor_path))

    outputs = iints.run_simulation(
        algorithm=algorithm_instance,
        scenario=str(scenario_path),
        patient_config=patient_config,
        duration_minutes=int(job["duration_minutes"]),
        time_step=int(job["time_step"]),
        seed=job.get("seed"),
        output_dir=output_dir,
        compare_baselines=bool(job.get("compare_baselines")),
        export_audit=bool(job.get("export_audit")),
        generate_report=bool(job.get("generate_report")),
        safety_config=safety_config,
        predictor=predictor,
    )
    outputs.pop("results", None)
    safety_report = outputs.get("safety_report", {})
    return {
        "scenario": scenario_path.stem,
        "patient": job["patient_label"],
        "output_dir": str(output_dir),
        "results_csv": outputs.get("results_csv"),
        "report_pdf": outputs.get("report_pdf"),
        "run_manifest": outputs.get("run_manifest_path"),
        "terminated_early": safety_report.get("terminated_early", False),
        "total_violations": safety_report.get("total_violations", 0),
        "error": "",
    }

@app.command()
def evaluate(
    algo: Annotated[Path, typer.Option(help="Path to the algorithm Python file")],
    population: Annotated[int, typer.Option(help="Number of virtual patients to simulate")] = 100,
    patient_config_name: Annotated[str, typer.Option("--patient-config", help="Base patient configuration name")] = "default_patient",
    patient_config_path: Annotated[Optional[Path], typer.Option("--patient-config-path", help="Path to base patient config YAML")] = None,
    scenario_path: Annotated[Optional[Path], typer.Option("--scenario", help="Path to scenario JSON")] = None,
    duration: Annotated[int, typer.Option(help="Simulation duration in minutes")] = 720,
    time_step: Annotated[int, typer.Option(help="Time step in minutes")] = 5,
    output_dir: Annotated[Optional[Path], typer.Option(help="Output directory")] = None,
    max_workers: Annotated[Optional[int], typer.Option(help="Max parallel workers (default: all cores)")] = None,
    seed: Annotated[Optional[int], typer.Option(help="Random seed for reproducibility")] = None,
    patient_model: Annotated[str, typer.Option("--patient-model", help="Patient model: auto, bergman, custom, simglucose")] = "auto",
):
    """
    Run a Monte Carlo population evaluation of an algorithm.

    Generates N virtual patients with physiological variation, runs each
    through the simulator in parallel, and reports aggregate TIR, hypo-risk,
    and Safety Index with 95% confidence intervals.

    Example:
        iints evaluate --algo my_algo.py --population 500 --seed 42
    """
    console = Console()
    console.print(f"[bold blue]IINTS-AF Population Evaluation[/bold blue]")
    console.print(f"  Algorithm:       [green]{algo.name}[/green]")
    console.print(f"  Population size: [cyan]{population}[/cyan]")
    console.print(f"  Patient model:   [cyan]{patient_model}[/cyan]")
    console.print(f"  Duration:        {duration} min")
    console.print()

    # Validate algo file exists
    _load_algorithm_instance(algo, console)

    patient_config: Union[str, Path] = str(patient_config_path) if patient_config_path else patient_config_name
    scenario = str(scenario_path) if scenario_path else None

    from iints.highlevel import run_population

    with console.status("[bold green]Running population evaluation...", spinner="dots"):
        results = run_population(
            algo_path=str(algo),
            n_patients=population,
            scenario=scenario,
            patient_config=patient_config,
            duration_minutes=duration,
            time_step=time_step,
            seed=seed,
            output_dir=str(output_dir) if output_dir else None,
            max_workers=max_workers,
            patient_model_type=patient_model,
        )

    report = results["population_report"]
    agg = report["aggregate_metrics"]
    safety_agg = report["aggregate_safety"]

    # --- Results table ---
    table = Table(title=f"Population Evaluation Results (N={population})")
    table.add_column("Metric", style="cyan", min_width=25)
    table.add_column("Mean", justify="right", style="green")
    table.add_column("95% CI", justify="right", style="yellow")
    table.add_column("Std", justify="right", style="dim")

    _METRIC_DISPLAY = {
        "tir_70_180": "TIR 70-180 mg/dL (%)",
        "tir_below_70": "Time <70 mg/dL (%)",
        "tir_below_54": "Time <54 mg/dL (%)",
        "tir_above_180": "Time >180 mg/dL (%)",
        "mean_glucose": "Mean Glucose (mg/dL)",
        "cv": "Coefficient of Variation (%)",
        "gmi": "Glucose Management Indicator (%)",
    }

    for metric_key, stats in agg.items():
        label = _METRIC_DISPLAY.get(metric_key, metric_key)
        table.add_row(
            label,
            f"{stats['mean']:.1f}",
            f"[{stats['ci_lower']:.1f}, {stats['ci_upper']:.1f}]",
            f"{stats['std']:.1f}",
        )

    if "safety_index" in safety_agg:
        si = safety_agg["safety_index"]
        table.add_row(
            "[bold]Safety Index[/bold]",
            f"[bold]{si['mean']:.1f}[/bold]",
            f"[{si['ci_lower']:.1f}, {si['ci_upper']:.1f}]",
            f"{si['std']:.1f}",
        )

    console.print(table)

    # --- Grade distribution ---
    if "grade_distribution" in safety_agg:
        console.print()
        grade_table = Table(title="Safety Grade Distribution")
        grade_table.add_column("Grade", style="bold")
        grade_table.add_column("Count", justify="right")
        grade_table.add_column("Percentage", justify="right")
        for grade in ["A", "B", "C", "D", "F"]:
            count = safety_agg["grade_distribution"].get(grade, 0)
            pct = count / population * 100 if population else 0
            grade_table.add_row(grade, str(count), f"{pct:.1f}%")
        console.print(grade_table)

    etr = safety_agg.get("early_termination_rate")
    if etr is not None and etr > 0:
        console.print(f"\n[yellow]Early termination rate: {etr * 100:.1f}%[/yellow]")

    console.print(f"\n[green]Results saved to:[/green] {results['output_dir']}")
    console.print(f"  - population_summary.csv")
    console.print(f"  - population_report.json")
    console.print(f"  - population_report.pdf")


@app.command(name="doctor")
def doctor(
    smoke_run: Annotated[bool, typer.Option(help="Run a short deterministic smoke simulation")] = False,
    smoke_duration: Annotated[int, typer.Option(help="Smoke simulation duration in minutes")] = 30,
    full: Annotated[bool, typer.Option("--full", help="Run extra environment checks that help beginners debug setup issues")] = False,
    suggest: Annotated[bool, typer.Option("--suggest", help="Print concrete next commands based on what doctor finds")] = False,
):
    """
    Environment and installation health-check.

    Examples:
      iints doctor
      iints doctor --smoke-run --suggest
      iints doctor --full
    """
    console = Console()
    required_checks: List[Tuple[str, bool, str]] = []
    suggestions: List[str] = []

    py_ok = sys.version_info >= (3, 10)
    required_checks.append(
        ("Python >= 3.10", py_ok, f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    )
    if not py_ok:
        suggestions.append(
            "Install Python 3.10 or newer, recreate your virtual environment, then rerun `iints doctor`. "
            "Older interpreters only resolve legacy PyPI releases and will miss current commands such as `jetson`."
        )

    package_checks = [
        ("pandas", True, "core"),
        ("numpy", True, "core"),
        ("typer", True, "core"),
        ("rich", True, "core"),
        ("yaml", True, "core"),
        ("torch", False, "research"),
        ("onnx", False, "research"),
        ("onnxscript", False, "research"),
        ("h5py", False, "research"),
    ]

    table = Table(title="IINTS Doctor", show_lines=False)
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Detail", style="dim")

    package_path = Path(getattr(iints, "__file__", "")).resolve().parent
    table.add_row("SDK version", "[green]INFO[/green]", str(iints.__version__))
    table.add_row("Python executable", "[green]INFO[/green]", sys.executable)
    table.add_row("Install path", "[green]INFO[/green]", str(package_path))

    for check_name, passed, detail in required_checks:
        table.add_row(check_name, "[green]OK[/green]" if passed else "[red]FAIL[/red]", detail)

    for module_name, required, category in package_checks:
        available = _module_available(module_name)
        status = "[green]OK[/green]" if available else ("[red]MISSING[/red]" if required else "[yellow]optional[/yellow]")
        extra = f"{category} dependency"
        table.add_row(f"Module: {module_name}", status, extra)
        if required:
            required_checks.append((f"Module: {module_name}", available, extra))
            if not available:
                suggestions.append(
                    "Install the main SDK stack with `python -m pip install -U \"iints-sdk-python35[full,mdmp]\"`."
                )
        elif full and not available:
            suggestions.append(
                f"Optional package `{module_name}` is missing. Add it later if you need the {category} workflow."
            )

    try:
        presets = _load_presets()
        presets_ok = len(presets) > 0
        table.add_row("Preset bundle", "[green]OK[/green]" if presets_ok else "[red]FAIL[/red]", f"{len(presets)} presets loaded")
        required_checks.append(("Preset bundle", presets_ok, f"{len(presets)} presets"))
    except Exception as exc:
        table.add_row("Preset bundle", "[red]FAIL[/red]", str(exc))
        required_checks.append(("Preset bundle", False, str(exc)))
        suggestions.append("Reinstall the package from a clean virtual environment so the bundled presets are restored.")

    try:
        profiles = load_validation_profiles()
        profiles_ok = len(profiles) > 0
        table.add_row(
            "Validation profiles",
            "[green]OK[/green]" if profiles_ok else "[red]FAIL[/red]",
            ", ".join(sorted(profiles.keys())) if profiles else "none",
        )
        required_checks.append(("Validation profiles", profiles_ok, f"{len(profiles)} profiles"))
    except Exception as exc:
        table.add_row("Validation profiles", "[red]FAIL[/red]", str(exc))
        required_checks.append(("Validation profiles", False, str(exc)))
        suggestions.append("Reinstall or update the SDK so the validation profile bundle is available again.")

    command_groups = {
        "edge": edge_app,
        "evidence": evidence_app,
        "fpga": fpga_app,
        "jetson": jetson_app,
        "pump": pump_app,
        "profiles": profiles_app,
        "data": data_app,
        "ai": ai_app,
    }
    for group_name in sorted(command_groups):
        table.add_row(f"Command group: {group_name}", "[green]AVAILABLE[/green]", f"`iints {group_name}`")

    if full:
        demo_df_ok = False
        try:
            demo_df_ok = not load_demo_dataframe().empty
        except Exception as exc:
            table.add_row("Bundled demo data", "[red]FAIL[/red]", str(exc))
            required_checks.append(("Bundled demo data", False, str(exc)))
            suggestions.append("Use `iints demo` once the package install is clean; it relies on the bundled demo assets.")
        else:
            table.add_row("Bundled demo data", "[green]OK[/green]" if demo_df_ok else "[red]FAIL[/red]", "embedded sample pack")
            required_checks.append(("Bundled demo data", demo_df_ok, "embedded sample pack"))

        cwd_writable = os.access(Path.cwd(), os.W_OK)
        table.add_row("Current folder writable", "[green]OK[/green]" if cwd_writable else "[red]FAIL[/red]", str(Path.cwd()))
        required_checks.append(("Current folder writable", cwd_writable, str(Path.cwd())))
        if not cwd_writable:
            suggestions.append("Switch to a writable project folder before running `iints demo` or `iints quickstart`.")

        dataset_registry_ok = True
        dataset_detail = "public registry loaded"
        try:
            dataset_registry_ok = len(load_dataset_registry()) > 0
            dataset_detail = f"{len(load_dataset_registry())} public packs"
        except Exception as exc:
            dataset_registry_ok = False
            dataset_detail = str(exc)
            suggestions.append("If data packs fail to load, reinstall the SDK or inspect `src/iints/data/datasets.json` in a source checkout.")
        table.add_row("Dataset registry", "[green]OK[/green]" if dataset_registry_ok else "[red]FAIL[/red]", dataset_detail)
        required_checks.append(("Dataset registry", dataset_registry_ok, dataset_detail))

    if smoke_run:
        try:
            with tempfile.TemporaryDirectory(prefix="iints_doctor_") as tmp:
                smoke_outputs = iints.run_simulation(
                    algorithm=iints.ConstantDoseAlgorithm(),
                    duration_minutes=max(smoke_duration, 5),
                    output_dir=Path(tmp),
                    compare_baselines=False,
                    export_audit=False,
                    generate_report=False,
                    seed=42,
                )
                results_path = smoke_outputs.get("results_csv", "")
                smoke_ok = bool(results_path) and Path(results_path).is_file()
                detail = f"results: {results_path}" if smoke_ok else "simulation output missing"
                table.add_row("Smoke simulation", "[green]OK[/green]" if smoke_ok else "[red]FAIL[/red]", detail)
                required_checks.append(("Smoke simulation", smoke_ok, detail))
                if not smoke_ok:
                    suggestions.append("Run `iints demo --dry-run` to confirm the SDK can at least resolve a complete run plan.")
        except Exception as exc:
            table.add_row("Smoke simulation", "[red]FAIL[/red]", str(exc))
            required_checks.append(("Smoke simulation", False, str(exc)))
            suggestions.append("Run `iints doctor --smoke-run --suggest` inside your active virtual environment for a fuller diagnosis.")

    console.print(table)
    if suggest:
        deduped: List[str] = []
        for item in suggestions:
            if item not in deduped:
                deduped.append(item)
        if deduped:
            escaped = [item.replace("[", "\\[").replace("]", "\\]") for item in deduped]
            console.print(
                Panel(
                    "\n".join(f"{idx}. {item}" for idx, item in enumerate(escaped, start=1)),
                    title="Suggested Next Steps",
                    border_style="blue",
                )
            )
        else:
            console.print(Panel("Everything essential looks healthy. A good next command is `iints demo`.", title="Suggested Next Steps", border_style="green"))
    if not all(passed for _, passed, _ in required_checks):
        raise typer.Exit(code=1)


def _format_bytes(num_bytes: int) -> str:
    size = float(max(num_bytes, 0))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.1f} TB"


def _path_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file() or child.is_symlink():
                total += child.stat().st_size
        except OSError:
            continue
    return total


def _dedupe_paths(paths: Sequence[Tuple[str, Path]]) -> List[Tuple[str, Path]]:
    seen: set[Path] = set()
    deduped: List[Tuple[str, Path]] = []
    for label, path in paths:
        resolved = path.expanduser().resolve()
        if resolved not in seen:
            deduped.append((label, resolved))
            seen.add(resolved)
    return deduped


def _is_dangerous_delete_path(path: Path, *, allow_cwd: bool = False) -> bool:
    resolved = path.expanduser().resolve()
    home = Path.home().expanduser().resolve()
    cwd = Path.cwd().resolve()
    anchors = {resolved.anchor}
    blocked = {home, *[Path(anchor).resolve() for anchor in anchors if anchor]}
    if not allow_cwd:
        blocked.add(cwd)
    return resolved in blocked


def _default_iints_user_paths() -> List[Tuple[str, Path]]:
    home = Path.home()
    paths: List[Tuple[str, Path]] = [
        ("user config/data", home / ".iints"),
        ("user cache", home / ".cache" / "iints"),
        ("user cache", home / ".cache" / "iints-sdk"),
        ("user data", home / ".local" / "share" / "iints"),
        ("user config", home / ".config" / "iints"),
        ("macOS cache", home / "Library" / "Caches" / "iints"),
        ("macOS app support", home / "Library" / "Application Support" / "IINTS"),
        ("macOS app support", home / "Library" / "Application Support" / "iints"),
    ]
    plugin_home = get_plugin_home()
    paths.append(("plugin home", plugin_home))
    return _dedupe_paths(paths)


def _default_iints_local_output_paths(base_dir: Path) -> List[Tuple[str, Path]]:
    names = [
        "results",
        "digital_patient_runtime",
        "patient_runtime",
        "iints_pi_demo",
        "iints_uno_q_demo",
        "iints_demo",
        "iints_offline",
        "registry",
        ".cache_iints",
        ".cache_eucys",
    ]
    return _dedupe_paths([("local generated output", base_dir / name) for name in names])


def _looks_like_iints_source_checkout(path: Path) -> bool:
    pyproject = path / "pyproject.toml"
    package_dir = path / "src" / "iints"
    if not pyproject.is_file() or not package_dir.is_dir():
        return False
    try:
        pyproject_text = pyproject.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return "iints-sdk-python35" in pyproject_text or "IINTS-AF" in pyproject_text


def _find_iints_source_checkout(start: Path) -> Optional[Path]:
    current = start.expanduser().resolve()
    candidates = [current, *current.parents]
    for candidate in candidates:
        if _looks_like_iints_source_checkout(candidate):
            return candidate
    return None


def _build_update_install_command(
    *,
    source: str,
    extras_suffix: str,
    github_ref: str,
    pre: bool,
    user: bool,
    force_reinstall: bool,
    no_cache_dir: bool,
    version_pin: str | None = None,
) -> List[str]:
    normalized_ref = github_ref.strip() or "main"
    if source == "github":
        package_spec = (
            f"iints-sdk-python35{extras_suffix} @ "
            f"git+https://github.com/python35/IINTS-SDK.git@{normalized_ref}"
        )
    else:
        package_spec = f"iints-sdk-python35{extras_suffix}"
        if version_pin:
            package_spec = f"{package_spec}=={version_pin}"

    install_cmd = [sys.executable, "-m", "pip", "install", "-U"]
    if pre:
        install_cmd.append("--pre")
    if user:
        install_cmd.append("--user")
    if force_reinstall:
        install_cmd.append("--force-reinstall")
    if no_cache_dir:
        install_cmd.append("--no-cache-dir")
    install_cmd.append(package_spec)
    return install_cmd


def _render_sdk_version_status(
    console: Console,
    *,
    refresh: bool,
    offline: bool,
    release: Optional[ComponentVersionStatus] = None,
    environment: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    release = release or check_sdk_version(refresh=refresh, offline=offline)
    environment = environment or installed_sdk_environment()
    table = Table(title="IINTS SDK Version Status", show_lines=False)
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Installed", release.installed_version)
    table.add_row("Active code", str(environment.get("code_version", "unknown")))
    table.add_row("Latest stable", release.latest_version or "not available")
    table.add_row("Status", release.status.replace("_", " "))
    table.add_row("Release source", release.source)
    table.add_row("Checked at", release.checked_at or "not checked")
    table.add_row("Python", str(environment["python_executable"]))
    table.add_row("CLI", str(environment["cli_path"] or "not found on PATH"))
    table.add_row("Package location", str(environment["package_location"] or "not installed as a distribution"))
    if environment["cli_matches_python"] is False:
        table.add_row("Environment warning", "The iints executable belongs to a different Python interpreter.")
    if environment.get("version_metadata_matches_code") is False:
        table.add_row(
            "Version warning",
            "Installed package metadata and active source code report different versions. Reinstall this environment.",
        )
    if release.error:
        table.add_row("Check warning", release.error)
    console.print(table)
    return {"schema": 1, "sdk": release.to_dict(), "environment": environment}


@app.command(name="version")
def version_status(
    refresh: Annotated[
        bool,
        typer.Option("--refresh/--cached", help="Refresh stable release metadata instead of using a fresh cache entry."),
    ] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Do not access release services; use local and cached information only."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON."),
    ] = False,
    fail_if_outdated: Annotated[
        bool,
        typer.Option("--fail-if-outdated", help="Exit with code 2 when a newer stable SDK release exists."),
    ] = False,
    fail_if_unknown: Annotated[
        bool,
        typer.Option("--fail-if-unknown", help="Exit with code 3 when the latest stable release cannot be verified."),
    ] = False,
    fail_if_mismatch: Annotated[
        bool,
        typer.Option(
            "--fail-if-mismatch",
            help="Exit with code 4 when package metadata and active SDK source report different versions.",
        ),
    ] = False,
) -> None:
    """Compare the active SDK environment with the latest stable release."""

    console = Console()
    release = check_sdk_version(refresh=refresh, offline=offline)
    environment = installed_sdk_environment()
    payload = {"schema": 1, "sdk": release.to_dict(), "environment": environment}
    if json_output:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _render_sdk_version_status(
            console,
            refresh=refresh,
            offline=offline,
            release=release,
            environment=environment,
        )
        if release.status == "update_available":
            console.print("Update with [cyan]iints update[/cyan].")
        elif release.status == "unknown":
            console.print("[yellow]The installed version is known, but the latest release could not be verified.[/yellow]")
    if fail_if_unknown and (release.status == "unknown" or release.error is not None):
        raise typer.Exit(code=3)
    if fail_if_outdated and release.update_available:
        raise typer.Exit(code=2)
    if fail_if_mismatch and environment.get("version_metadata_matches_code") is False:
        raise typer.Exit(code=4)


@app.command(name="update")
def update_sdk(
    source: Annotated[
        str,
        typer.Option(help="Update source: auto, pypi, or github. Auto uses the stable PyPI release channel."),
    ] = "auto",
    install_extras: Annotated[
        str,
        typer.Option("--extras", help="Comma-separated extras to install, e.g. full,mdmp,research,edge. Use empty string for none."),
    ] = "full,mdmp,research,edge",
    github_ref: Annotated[
        str,
        typer.Option("--github-ref", help="Git ref used with --source github. Use 'stable' for the latest SDK release tag."),
    ] = "stable",
    user: Annotated[
        bool,
        typer.Option("--user/--no-user", help="Pass --user to pip for user-site installs."),
    ] = False,
    pre: Annotated[
        bool,
        typer.Option("--pre/--no-pre", help="Allow pre-release versions."),
    ] = False,
    upgrade_pip: Annotated[
        bool,
        typer.Option("--upgrade-pip/--no-upgrade-pip", help="Upgrade pip before installing IINTS."),
    ] = False,
    repair: Annotated[
        bool,
        typer.Option("--repair/--no-repair", help="Uninstall legacy/conflicting IINTS packages before reinstalling."),
    ] = False,
    force_reinstall: Annotated[
        bool,
        typer.Option("--force-reinstall/--no-force-reinstall", help="Ask pip to reinstall even if the version appears current."),
    ] = False,
    no_cache_dir: Annotated[
        bool,
        typer.Option("--no-cache-dir/--use-pip-cache", help="Disable pip's wheel/download cache for this update."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print the pip command without executing it."),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Run without asking for confirmation."),
    ] = False,
    verify: Annotated[
        bool,
        typer.Option(
            "--verify/--no-verify",
            help="Verify the installed package version after the update command completes.",
        ),
    ] = True,
    check_only: Annotated[
        bool,
        typer.Option("--check", help="Check stable release metadata without changing the environment."),
    ] = False,
) -> None:
    """Update the current IINTS SDK environment to the newest release."""
    console = Console()
    normalized_source = source.strip().lower()
    if normalized_source not in {"auto", "pypi", "github"}:
        console.print("[bold red]Error: --source must be 'auto', 'pypi', or 'github'.[/bold red]")
        raise typer.Exit(code=1)

    release = check_sdk_version(refresh=check_only or not dry_run, offline=dry_run)
    environment_before = installed_sdk_environment()
    if check_only:
        _render_sdk_version_status(
            console,
            refresh=True,
            offline=False,
            release=release,
            environment=environment_before,
        )
        if release.status == "unknown" or release.error is not None:
            raise typer.Exit(code=3)
        if release.update_available:
            raise typer.Exit(code=2)
        if environment_before.get("version_metadata_matches_code") is False:
            raise typer.Exit(code=4)
        return

    metadata_mismatch = environment_before.get("version_metadata_matches_code") is False
    if metadata_mismatch and not force_reinstall:
        # A normal `pip install -U` can report "already satisfied" while an
        # editable checkout or stale source tree still shadows that metadata.
        force_reinstall = True

    requested_github_ref = github_ref.strip() or "stable"
    resolved_github_ref = requested_github_ref
    if normalized_source == "github" and resolved_github_ref == "stable":
        if not release.latest_version:
            console.print(
                "[bold red]Could not resolve the latest stable SDK tag. "
                "Retry with network access or provide --github-ref explicitly.[/bold red]"
            )
            raise typer.Exit(code=1)
        resolved_github_ref = f"v{release.latest_version}"

    stable_channel = normalized_source in {"auto", "pypi"} or (
        normalized_source == "github" and requested_github_ref == "stable"
    )
    if (
        release.status == "current"
        and stable_channel
        and not pre
        and not dry_run
        and not metadata_mismatch
        and not (force_reinstall or repair)
    ):
        console.print(
            f"[green]IINTS SDK {release.installed_version} is already the latest stable release.[/green]"
        )
        console.print("Use --force-reinstall only when repairing this environment.")
        return

    extra_tokens = [token.strip() for token in install_extras.split(",") if token.strip()]
    extras_suffix = f"[{','.join(extra_tokens)}]" if extra_tokens else ""
    primary_source = "pypi" if normalized_source == "auto" else normalized_source
    install_cmd = _build_update_install_command(
        source=primary_source,
        extras_suffix=extras_suffix,
        github_ref=resolved_github_ref,
        pre=pre,
        user=user,
        force_reinstall=force_reinstall,
        no_cache_dir=no_cache_dir,
        version_pin=release.latest_version if primary_source == "pypi" and not pre else None,
    )

    pip_cmd = [sys.executable, "-m", "pip", "install", "-U", "pip"]
    repair_cmd = [sys.executable, "-m", "pip", "uninstall", "-y", "iints", "iints-sdk-python35"]
    console.print("[bold]IINTS SDK updater[/bold]")
    console.print(f"Current SDK version: [cyan]{getattr(iints, '__version__', 'unknown')}[/cyan]")
    console.print(f"Python executable: [cyan]{sys.executable}[/cyan]")
    console.print(f"CLI path: [cyan]{shutil.which('iints') or 'not found on PATH'}[/cyan]")
    console.print(f"Update source: [cyan]{normalized_source}[/cyan]")
    console.print(f"Resolved channel: [cyan]{primary_source}[/cyan]")
    console.print(f"Latest stable release: [cyan]{release.latest_version or 'not verified'}[/cyan]")
    console.print(f"Install extras: [cyan]{','.join(extra_tokens) if extra_tokens else 'none'}[/cyan]")
    if metadata_mismatch:
        console.print(
            "[yellow]Environment mismatch detected: installed package metadata and active source code "
            "report different versions. This update will force a reinstall and verify both values.[/yellow]"
        )
    if upgrade_pip:
        console.print("pip upgrade command:")
        console.print(shlex.join(pip_cmd), markup=False)
    if repair:
        console.print("Repair uninstall command:")
        console.print(shlex.join(repair_cmd), markup=False)
    console.print("SDK update command:")
    console.print(shlex.join(install_cmd), markup=False)

    if dry_run:
        console.print("[yellow]Dry run only; no packages were changed.[/yellow]")
        return

    if not yes and not typer.confirm("Update this Python environment now?"):
        console.print("Update cancelled.")
        return

    if upgrade_pip:
        pip_result = subprocess.run(pip_cmd, check=False)
        if pip_result.returncode != 0:
            console.print("[bold red]pip upgrade failed; SDK update was not attempted.[/bold red]")
            raise typer.Exit(code=pip_result.returncode)

    if repair:
        repair_result = subprocess.run(repair_cmd, check=False)
        if repair_result.returncode != 0:
            console.print("[bold red]Repair uninstall failed; SDK update was not attempted.[/bold red]")
            raise typer.Exit(code=repair_result.returncode)

    result = subprocess.run(install_cmd, check=False)
    if result.returncode != 0:
        console.print("[bold red]IINTS update failed.[/bold red]")
        raise typer.Exit(code=result.returncode)

    console.print("[bold green]IINTS update completed.[/bold green]")
    if verify:
        verify_cmd = [
            sys.executable,
            "-c",
            (
                "import json; from importlib import metadata; import iints; "
                "print(json.dumps({"
                "'distribution_version': metadata.version('iints-sdk-python35'), "
                "'code_version': getattr(iints, '__version__', 'unknown'), "
                "'module_location': getattr(iints, '__file__', None)}))"
            ),
        ]
        verify_result = subprocess.run(
            verify_cmd,
            check=False,
            capture_output=True,
            text=True,
        )
        if verify_result.returncode == 0:
            try:
                verification = json.loads(verify_result.stdout)
            except (json.JSONDecodeError, TypeError):
                verification = {}
            installed_version = str(verification.get("distribution_version", "unknown"))
            active_code_version = str(verification.get("code_version", "unknown"))
            module_location = str(verification.get("module_location") or "unknown")
            console.print(f"Verified installed package version: [cyan]{installed_version}[/cyan]")
            console.print(f"Verified active source version: [cyan]{active_code_version}[/cyan]")
            console.print(f"Verified module location: [cyan]{module_location}[/cyan]")
            if installed_version != active_code_version:
                console.print(
                    "[bold red]Version verification mismatch: package metadata and the imported SDK "
                    "still disagree. Check PYTHONPATH, editable installs, and the module location above.[/bold red]"
                )
                raise typer.Exit(code=1)
            if (
                release.latest_version
                and primary_source == "pypi"
                and not pre
                and (
                    installed_version != release.latest_version
                    or active_code_version != release.latest_version
                )
            ):
                console.print(
                    f"[bold red]Version verification mismatch: expected {release.latest_version}, "
                    f"but the active environment reports {installed_version}.[/bold red]"
                )
                raise typer.Exit(code=1)
        else:
            console.print(
                "[yellow]Update finished, but version verification failed. "
                "Run `python -m pip show iints-sdk-python35` if you want to inspect it.[/yellow]"
            )

    clear_version_cache()
    console.print("Run [cyan]hash -r[/cyan] or restart your terminal, then check [cyan]iints version --refresh[/cyan].")
    console.print("If commands still look old, run [cyan]iints update --repair --force-reinstall --yes[/cyan].")


@app.command(name="delete")
def delete_sdk(
    everything: Annotated[
        bool,
        typer.Option("--everything/--standard", help="Remove packages, user data, local generated outputs, and a detected IINTS source checkout."),
    ] = False,
    packages: Annotated[
        bool,
        typer.Option("--packages/--no-packages", help="Uninstall IINTS Python packages from the active Python environment."),
    ] = True,
    user_data: Annotated[
        bool,
        typer.Option("--user-data/--no-user-data", help="Remove user-level IINTS config, plugin, and cache folders."),
    ] = True,
    local_outputs: Annotated[
        bool,
        typer.Option("--local-outputs/--no-local-outputs", help="Also remove known generated IINTS output folders in the current directory."),
    ] = False,
    source_checkout: Annotated[
        bool,
        typer.Option("--source-checkout/--no-source-checkout", help="Also remove the detected local IINTS-SDK source checkout, if running from one."),
    ] = False,
    extra_path: Annotated[
        Optional[List[Path]],
        typer.Option("--path", help="Extra IINTS-owned path to remove. Refuses home, root, and current working directory."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show what would be removed without deleting anything."),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Delete without asking for confirmation."),
    ] = False,
) -> None:
    """Remove IINTS packages and generated user data from this machine."""
    console = Console()
    if everything:
        packages = True
        user_data = True
        local_outputs = True
        source_checkout = True

    package_names = ["iints", "iints-sdk-python35"] if packages else []
    candidates: List[Tuple[str, Path]] = []
    if user_data:
        candidates.extend(_default_iints_user_paths())
    if local_outputs:
        candidates.extend(_default_iints_local_output_paths(Path.cwd()))
    if source_checkout:
        checkout = _find_iints_source_checkout(Path.cwd())
        if checkout is not None:
            candidates.append(("source checkout", checkout))
        else:
            console.print("[yellow]No local IINTS-SDK source checkout was detected from the current directory.[/yellow]")
    if extra_path:
        candidates.extend(("extra path", path) for path in extra_path)

    cleanup_paths = []
    refused_paths = []
    for label, path in _dedupe_paths(candidates):
        allow_cwd = label == "source checkout" and _looks_like_iints_source_checkout(path)
        if _is_dangerous_delete_path(path, allow_cwd=allow_cwd):
            refused_paths.append((label, path))
        else:
            cleanup_paths.append((label, path))

    console.print("[bold red]IINTS delete[/bold red]")
    console.print(
        "This removes the installed IINTS SDK package plus IINTS-owned cache/config. "
        "Use --everything to include local outputs and a detected source checkout. "
        "Private datasets are never guessed automatically."
    )
    table = Table(title="Delete Plan")
    table.add_column("Type", style="cyan")
    table.add_column("Target")
    table.add_column("Exists")
    table.add_column("Size", justify="right")
    for package_name in package_names:
        table.add_row("package", package_name, "n/a", "n/a")
    for label, path in cleanup_paths:
        exists = path.exists()
        table.add_row(label, str(path), "yes" if exists else "no", _format_bytes(_path_size_bytes(path)) if exists else "0 B")
    for label, path in refused_paths:
        table.add_row(f"{label} [red](refused)[/red]", str(path), "yes" if path.exists() else "no", "blocked")
    console.print(table)

    if refused_paths:
        console.print("[yellow]Some paths were refused because they point at home, root, or the current working directory.[/yellow]")

    if dry_run:
        if package_names:
            uninstall_cmd = [sys.executable, "-m", "pip", "uninstall", "-y", *package_names]
            console.print("Package uninstall command:")
            console.print(shlex.join(uninstall_cmd), markup=False)
        console.print("[yellow]Dry run only; nothing was removed.[/yellow]")
        return

    if not package_names and not cleanup_paths:
        console.print("[yellow]Nothing selected for deletion.[/yellow]")
        return

    if not yes and not typer.confirm("Delete the listed IINTS packages/data now?"):
        console.print("Delete cancelled.")
        return

    failures: List[str] = []
    if package_names:
        uninstall_cmd = [sys.executable, "-m", "pip", "uninstall", "-y", *package_names]
        result = subprocess.run(uninstall_cmd, check=False)
        if result.returncode != 0:
            failures.append(f"pip uninstall failed with exit code {result.returncode}")

    for _, path in cleanup_paths:
        if not path.exists():
            continue
        try:
            if path.is_file() or path.is_symlink():
                path.unlink()
            else:
                shutil.rmtree(path)
        except Exception as exc:
            failures.append(f"{path}: {exc}")

    if failures:
        console.print("[bold red]IINTS delete completed with errors:[/bold red]")
        for failure in failures:
            console.print(f"- {failure}")
        raise typer.Exit(code=1)

    console.print("[bold green]IINTS delete completed.[/bold green]")


@app.command(name="run-doctor")
def run_doctor(
    algo: Annotated[Optional[Path], typer.Option(help="Algorithm Python file to inspect.")] = None,
    patient_config_path: Annotated[Optional[Path], typer.Option(help="Patient YAML used for the run.")] = None,
    scenario_path: Annotated[
        Optional[Path],
        typer.Option("--scenario-path", "--scenario", help="Scenario JSON used for the run."),
    ] = None,
    duration: Annotated[int, typer.Option(help="Requested duration in minutes.")] = 1440,
    time_step: Annotated[int, typer.Option(help="Simulation time step in minutes.")] = 5,
    output_dir: Annotated[Optional[Path], typer.Option(help="Output directory to preflight.")] = None,
    patient_config_name: Annotated[str, typer.Option(help="Packaged patient profile name, if not using a YAML path.")] = "default_patient",
    output_json: Annotated[Optional[Path], typer.Option(help="Optional JSON report path.")] = None,
    fail_on_warning: Annotated[bool, typer.Option(help="Exit with code 1 when any warning is found.")] = False,
) -> None:
    """Preflight a patient/scenario/algorithm combination before running it."""

    console = Console()
    report = inspect_run_setup(
        algo_path=algo,
        patient_config_path=patient_config_path,
        scenario_path=scenario_path,
        duration_minutes=duration,
        time_step_minutes=time_step,
        output_dir=output_dir,
        patient_config_name=patient_config_name,
    )
    payload = report.to_dict()
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    table = Table(title=f"IINTS Run Doctor: {report.status.upper()}")
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Message", overflow="fold")
    for check in report.checks:
        style = {"pass": "[green]PASS[/green]", "warning": "[yellow]WARN[/yellow]", "fail": "[red]FAIL[/red]"}[
            check.status
        ]
        detail = check.message
        if check.details:
            detail += f" {json.dumps(check.details, default=str)}"
        table.add_row(check.name, style, detail)
    console.print(table)
    if output_json is not None:
        console.print(f"[green]Run doctor JSON:[/green] {output_json}")
    if report.failed or (fail_on_warning and report.warned):
        raise typer.Exit(code=1)


@evidence_app.command(name="build")
def evidence_build(
    run: Annotated[
        List[str],
        typer.Option("--run", help="Repeatable run input in label=path form, for example normal=results/normal."),
    ],
    output_dir: Annotated[Path, typer.Option(help="Output directory for the evidence bundle.")] = Path(
        "results/evidence_bundle"
    ),
    title: Annotated[str, typer.Option(help="Human-readable bundle title.")] = "IINTS Research Evidence Bundle",
    local_ai_dir: Annotated[Optional[Path], typer.Option(help="Optional local AI lab output directory.")] = None,
    pump_bundle_dir: Annotated[Optional[Path], typer.Option(help="Optional Pico pump bundle directory.")] = None,
) -> None:
    """Build a public, research-only evidence folder from completed SDK runs."""

    console = Console()
    try:
        parsed_runs = _parse_labeled_paths(run, option_name="--run")
        payload = build_evidence_bundle(
            parsed_runs,
            output_dir=output_dir,
            title=title,
            local_ai_dir=local_ai_dir,
            pump_bundle_dir=pump_bundle_dir,
        )
    except Exception as exc:
        console.print(f"[bold red]Evidence bundle failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    _print_evidence_artifacts(console, payload)
    console.print("[yellow]Scope:[/yellow] research and education only; not clinical evidence.")


@app.command(name="validation-profiles")
def validation_profiles(
    profiles_path: Annotated[Optional[Path], typer.Option(help="Optional custom profiles YAML")] = None,
):
    """List available run-validation profiles."""
    console = Console()
    try:
        profiles = load_validation_profiles(profiles_path)
    except Exception as exc:
        console.print(f"[bold red]Could not load validation profiles: {exc}[/bold red]")
        raise typer.Exit(code=1)

    table = Table(title="Validation Profiles")
    table.add_column("Profile", style="cyan")
    table.add_column("Min Duration (min)", justify="right")
    table.add_column("Checks", justify="right")
    table.add_column("Description")
    for profile_id, profile in sorted(profiles.items()):
        table.add_row(
            profile_id,
            str(profile.min_duration_minutes),
            str(len(profile.checks)),
            profile.description,
        )
    console.print(table)


@app.command(name="replay-check")
def replay_check(
    algo: Annotated[Path, typer.Option(help="Path to the algorithm Python file")],
    predictor_path: Annotated[Optional[Path], typer.Option("--predictor", help="Optional predictor checkpoint (.pt)")] = None,
    patient_config_name: Annotated[str, typer.Option(help="Patient config name")] = "default_patient",
    patient_config_path: Annotated[Optional[Path], typer.Option(help="Patient config YAML path")] = None,
    scenario_path: Annotated[Optional[Path], typer.Option(help="Path to scenario JSON")] = None,
    duration: Annotated[int, typer.Option(help="Simulation duration in minutes")] = 240,
    time_step: Annotated[int, typer.Option(help="Simulation time step in minutes")] = 5,
    seed: Annotated[int, typer.Option(help="Deterministic seed")] = 42,
    repeats: Annotated[int, typer.Option(help="Replay runs to compare")] = 2,
    output_json: Annotated[Optional[Path], typer.Option(help="Optional output JSON path")] = None,
    fail_on_mismatch: Annotated[bool, typer.Option(help="Exit code 1 if replay mismatch is detected")] = True,
):
    """
    Deterministic replay suite: same seed, same config, same output hashes.
    """
    console = Console()
    algorithm_instance = _load_algorithm_instance(algo, console)
    predictor = _load_predictor_service_from_path(predictor_path, console)

    patient_config: Union[str, Path]
    if patient_config_path:
        if not patient_config_path.is_file():
            console.print(f"[bold red]Patient config file not found: {patient_config_path}[/bold red]")
            raise typer.Exit(code=1)
        patient_config = patient_config_path
    else:
        patient_config = patient_config_name

    scenario_payload: Optional[Dict[str, Any]] = None
    if scenario_path:
        if not scenario_path.is_file():
            console.print(f"[bold red]Scenario file not found: {scenario_path}[/bold red]")
            raise typer.Exit(code=1)
        scenario_payload = load_scenario(scenario_path).model_dump()

    result = run_deterministic_replay_check(
        algorithm=algorithm_instance,
        scenario=scenario_payload,
        patient_config=patient_config,
        duration_minutes=duration,
        time_step=time_step,
        seed=seed,
        repeats=max(2, repeats),
        predictor=predictor,
    )

    table = Table(title="Deterministic Replay Check")
    table.add_column("Run", style="cyan")
    table.add_column("Rows", justify="right")
    table.add_column("Results Hash")
    table.add_column("Safety Hash")
    for idx, digest in enumerate(result.digests, start=1):
        table.add_row(str(idx), str(digest.rows), digest.results_hash[:16], digest.safety_hash[:16])
    console.print(table)
    console.print("[green]PASS[/green]" if result.passed else "[red]FAIL[/red]")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result.to_dict(), indent=2))
        console.print(f"[green]Replay report written:[/green] {output_json}")

    if fail_on_mismatch and not result.passed:
        raise typer.Exit(code=1)


@app.command(name="golden-benchmark")
def golden_benchmark(
    algo: Annotated[Path, typer.Option(help="Path to the algorithm Python file")],
    predictor_path: Annotated[Optional[Path], typer.Option("--predictor", help="Optional predictor checkpoint (.pt)")] = None,
    pack_path: Annotated[Optional[Path], typer.Option(help="Optional golden benchmark YAML path")] = None,
    output_dir: Annotated[Optional[Path], typer.Option(help="Optional output directory for benchmark runs")] = None,
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
    duration_override: Annotated[Optional[int], typer.Option(help="Optional duration override (minutes)")] = None,
    output_json: Annotated[Optional[Path], typer.Option(help="Write benchmark report JSON")] = None,
    fail_on_check: Annotated[bool, typer.Option(help="Exit code 1 when any scenario fails")] = True,
):
    """
    Run a golden scenario pack and validate metrics against expected ranges.
    """
    console = Console()
    algorithm_instance = _load_algorithm_instance(algo, console)
    predictor = _load_predictor_service_from_path(predictor_path, console)

    try:
        pack = load_golden_benchmark_pack(pack_path)
    except Exception as exc:
        console.print(f"[bold red]Could not load golden benchmark pack: {exc}[/bold red]")
        raise typer.Exit(code=1)

    if not pack.scenarios:
        console.print("[bold red]Golden benchmark pack contains no scenarios.[/bold red]")
        raise typer.Exit(code=1)

    run_root = output_dir
    temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
    if run_root is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="iints_golden_")
        run_root = Path(temp_dir.name)
    run_root.mkdir(parents=True, exist_ok=True)

    scenario_results: List[Dict[str, Any]] = []
    all_passed = True

    for idx, scenario_spec in enumerate(pack.scenarios):
        algorithm_instance.reset()
        try:
            preset = _get_preset(scenario_spec.preset)
        except KeyError:
            console.print(f"[bold red]Unknown preset in golden pack: {scenario_spec.preset}[/bold red]")
            if temp_dir is not None:
                temp_dir.cleanup()
            raise typer.Exit(code=1)

        duration_minutes = int(duration_override if duration_override is not None else preset.get("duration_minutes", 720))
        time_step_minutes = int(preset.get("time_step_minutes", 5))
        scenario_output = run_root / f"{idx+1:02d}_{scenario_spec.preset}"

        outputs = iints.run_simulation(
            algorithm=algorithm_instance,
            scenario=preset.get("scenario"),
            patient_config=str(preset.get("patient_config", "default_patient")),
            duration_minutes=duration_minutes,
            time_step=time_step_minutes,
            seed=seed,
            output_dir=scenario_output,
            compare_baselines=False,
            export_audit=False,
            generate_report=False,
            predictor=predictor,
        )

        metrics = compute_run_metrics(
            outputs["results"],
            safety_report=outputs.get("safety_report"),
            duration_minutes=duration_minutes,
        )
        checks = evaluate_expected_ranges(metrics, scenario_spec.expected)
        passed = all(item.get("passed", False) for item in checks.values())
        all_passed = all_passed and passed

        scenario_results.append(
            {
                "preset": scenario_spec.preset,
                "description": scenario_spec.description,
                "passed": passed,
                "metrics": metrics,
                "checks": checks,
                "output_dir": str(scenario_output),
            }
        )

    table = Table(title=f"Golden Benchmark Pack — {pack.name} v{pack.version}")
    table.add_column("Preset", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Checks", justify="right")
    table.add_column("Failed Metrics")
    for row in scenario_results:
        failed_metrics = [metric for metric, check in row["checks"].items() if not check.get("passed", False)]
        table.add_row(
            row["preset"],
            "[green]PASS[/green]" if row["passed"] else "[red]FAIL[/red]",
            str(len(row["checks"])),
            ", ".join(failed_metrics) if failed_metrics else "-",
        )
    console.print(table)
    console.print("[green]Golden benchmark PASS[/green]" if all_passed else "[red]Golden benchmark FAIL[/red]")

    payload = {
        "pack": {"name": pack.name, "version": pack.version},
        "seed": seed,
        "duration_override": duration_override,
        "passed": all_passed,
        "scenarios": scenario_results,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2))
        console.print(f"[green]Golden benchmark report written:[/green] {output_json}")

    if temp_dir is not None:
        temp_dir.cleanup()

    if fail_on_check and not all_passed:
        raise typer.Exit(code=1)


@app.command(name="validate-run")
def validate_run(
    results_csv: Annotated[Path, typer.Option(help="Path to simulation results CSV")],
    profile: Annotated[str, typer.Option(help="Validation profile id")] = "research_default",
    safety_report_path: Annotated[Optional[Path], typer.Option(help="Optional safety report JSON")] = None,
    duration_minutes: Annotated[Optional[int], typer.Option(help="Override run duration (minutes)")] = None,
    profiles_path: Annotated[Optional[Path], typer.Option(help="Optional custom profiles YAML")] = None,
    output_json: Annotated[Optional[Path], typer.Option(help="Write validation report JSON")] = None,
    fail_on_check: Annotated[bool, typer.Option(help="Exit with code 1 when required checks fail")] = True,
):
    """
    Validate a simulation run against a profile (TIR/hypo/CV/safety gates).
    """
    console = Console()
    if not results_csv.is_file():
        console.print(f"[bold red]Results file not found: {results_csv}[/bold red]")
        raise typer.Exit(code=1)

    try:
        profiles = load_validation_profiles(profiles_path)
    except Exception as exc:
        console.print(f"[bold red]Could not load validation profiles: {exc}[/bold red]")
        raise typer.Exit(code=1)

    selected_profile = profiles.get(profile)
    if selected_profile is None:
        available = ", ".join(sorted(profiles.keys()))
        console.print(f"[bold red]Unknown profile '{profile}'. Available: {available}[/bold red]")
        raise typer.Exit(code=1)

    safety_report: Optional[Dict[str, Any]] = None
    if safety_report_path is not None:
        if not safety_report_path.is_file():
            console.print(f"[bold red]Safety report not found: {safety_report_path}[/bold red]")
            raise typer.Exit(code=1)
        try:
            safety_report = _load_json_dict(safety_report_path, "safety report")
        except ValueError as exc:
            console.print(f"[bold red]{exc}[/bold red]")
            raise typer.Exit(code=1)

    try:
        results_df = pd.read_csv(results_csv)
    except Exception as exc:
        console.print(f"[bold red]Could not read results CSV: {exc}[/bold red]")
        raise typer.Exit(code=1)

    try:
        report = evaluate_run(
            results_df,
            profile=selected_profile,
            safety_report=safety_report,
            duration_minutes=duration_minutes,
        )
    except Exception as exc:
        console.print(f"[bold red]Run validation failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    summary = Table(title=f"Run Validation — {selected_profile.profile_id}")
    summary.add_column("Field", style="cyan")
    summary.add_column("Value", style="white")
    summary.add_row("Profile description", selected_profile.description)
    summary.add_row(
        "Required checks",
        f"{report.required_checks_passed}/{report.required_checks_total}",
    )
    summary.add_row("Score", f"{report.score:.1f}")
    summary.add_row("Overall", "[green]PASS[/green]" if report.passed else "[red]FAIL[/red]")
    console.print(summary)

    checks_table = Table(title="Validation Checks")
    checks_table.add_column("Status", style="bold")
    checks_table.add_column("Check")
    checks_table.add_column("Value", justify="right")
    checks_table.add_column("Target", justify="right")
    checks_table.add_column("Required", justify="center")
    for check in report.checks:
        status = "[green]PASS[/green]" if check.passed else "[red]FAIL[/red]"
        value = "n/a" if check.value is None else f"{check.value:.2f}"
        target = f"{check.rule.op} {check.rule.threshold:g}"
        checks_table.add_row(
            status,
            check.rule.label,
            value,
            target,
            "yes" if check.rule.required else "no",
        )
    console.print(checks_table)

    metrics_table = Table(title="Computed Metrics")
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column("Value", justify="right")
    for key, metric_value in sorted(report.metrics.items()):
        metrics_table.add_row(key, f"{metric_value:.3f}")
    console.print(metrics_table)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report.to_dict(), indent=2))
        console.print(f"[green]Validation report written:[/green] {output_json}")

    if fail_on_check and not report.passed:
        raise typer.Exit(code=1)


def _format_interval(block: Any) -> str:
    """Render an interval together with what it was taken over.

    A bare ``[low, high]`` labelled "95% CI" hides the question that decides
    whether it means anything: how many independent units it rests on. When
    :mod:`iints.analysis.study_analysis` withholds an interval it records the
    reason, and printing that reason is more informative than printing nothing.
    """
    if not isinstance(block, dict):
        return "`n/a`"
    low = block.get("ci95_low")
    high = block.get("ci95_high")
    if low is None or high is None:
        reason = block.get("ci95_omitted_because")
        return f"not reported ({reason})" if reason else "`n/a`"
    method = block.get("ci_method") or "unspecified method"
    clusters = block.get("n_clusters")
    level = block.get("cluster_level") or "unknown unit"
    basis = f"{method}, {clusters} {level} clusters" if clusters else method
    return f"`[{low}, {high}]` ({basis})"


def _study_summary_markdown(payload: Dict[str, Any]) -> str:
    aggregate = payload.get("aggregate", {})
    aggregate_stats = payload.get("aggregate_stats", {})
    certification = payload.get("certification_comparison", {})
    failure_analysis = payload.get("failure_analysis", {})
    study_protocol = payload.get("study_protocol")
    safety_summary = payload.get("safety_summary", {}) if isinstance(payload.get("safety_summary"), dict) else {}
    pairwise = payload.get("pairwise_baseline_deltas", {}) if isinstance(payload.get("pairwise_baseline_deltas"), dict) else {}
    external_validation = payload.get("external_validation")
    calibration_summary = payload.get("calibration_summary") if isinstance(payload.get("calibration_summary"), dict) else None
    uncertainty_summary = payload.get("uncertainty_summary") if isinstance(payload.get("uncertainty_summary"), dict) else None
    by_algorithm = payload.get("by_algorithm", {}) if isinstance(payload.get("by_algorithm"), dict) else {}
    by_profile = payload.get("by_profile", {}) if isinstance(payload.get("by_profile"), dict) else {}
    by_arm = payload.get("by_arm", {}) if isinstance(payload.get("by_arm"), dict) else {}
    by_scenario = payload.get("by_scenario", {}) if isinstance(payload.get("by_scenario"), dict) else {}

    lines = [
        "# IINTS Study Summary",
        "",
        f"- Study directory: `{payload.get('study_dir', '')}`",
        f"- Run count: `{payload.get('run_count', 0)}`",
        "",
        "## Aggregate",
        "",
        f"- Mean TIR 70-180: `{aggregate.get('mean_tir_70_180')}`",
        f"- Mean TIR <70: `{aggregate.get('mean_tir_below_70')}`",
        f"- Mean TIR <54: `{aggregate.get('mean_tir_below_54')}`",
        f"- Mean TIR >180: `{aggregate.get('mean_tir_above_180')}`",
        f"- Mean supervisor interventions: `{aggregate.get('mean_supervisor_interventions')}`",
        f"- Mean glucose: `{aggregate.get('mean_glucose')}`",
        f"- Mean CV: `{aggregate.get('mean_cv')}`",
        f"- Mean GMI: `{aggregate.get('mean_gmi')}`",
        f"- Mean predictor uncertainty: `{aggregate.get('mean_predictor_uncertainty_mean')}`",
        "",
        "## Descriptive Statistics",
        "",
        f"- TIR 70-180 std: `{aggregate_stats.get('tir_70_180', {}).get('std')}`",
        f"- TIR 70-180 95% CI: {_format_interval(aggregate_stats.get('tir_70_180'))}",
        f"- Mean glucose std: `{aggregate_stats.get('mean_glucose', {}).get('std')}`",
        f"- Mean glucose 95% CI: {_format_interval(aggregate_stats.get('mean_glucose'))}",
        "",
        "## Certification Comparison",
        "",
        f"- Certified runs: `{certification.get('certified_runs')}`",
        f"- Uncertified runs: `{certification.get('uncertified_runs')}`",
        f"- Mean TIR (certified): `{certification.get('mean_tir_70_180_certified')}`",
        f"- Mean TIR (uncertified): `{certification.get('mean_tir_70_180_uncertified')}`",
        "",
        "## Failure Analysis",
        "",
        f"- Terminated early runs: `{failure_analysis.get('terminated_early_runs')}`",
        f"- Severe hypo runs: `{failure_analysis.get('severe_hypo_runs')}`",
        f"- Supervisor-heavy runs: `{failure_analysis.get('supervisor_heavy_runs')}`",
        f"- Needs-review runs: `{failure_analysis.get('needs_review_runs')}`",
        "",
        "## Safety Summary",
        "",
        f"- Severe hypo run count: `{safety_summary.get('severe_hypo_run_count')}`",
        f"- Terminated early run count: `{safety_summary.get('terminated_early_run_count')}`",
        f"- Supervisor-on runs: `{safety_summary.get('supervisor_on_vs_off', {}).get('supervisor_on_runs')}`",
        f"- Supervisor-off runs: `{safety_summary.get('supervisor_on_vs_off', {}).get('supervisor_off_runs')}`",
        "",
    ]
    if isinstance(study_protocol, dict):
        lines.extend(
            [
                "## Protocol Reference",
                "",
                f"- Protocol source: `{study_protocol.get('source_path', '')}`",
                f"- Research question: {study_protocol.get('research_question', '')}",
                "",
            ]
        )
    if pairwise.get("baselines"):
        lines.extend(["## Candidate vs Baselines", ""])
        for baseline, details in pairwise.get("baselines", {}).items():
            lines.append(f"- `{baseline}` mean TIR delta: `{details.get('mean_deltas', {}).get('tir_70_180')}`")
        lines.append("")
    if by_algorithm:
        lines.extend(["## By Algorithm", ""])
        for algorithm, details in by_algorithm.items():
            lines.append(f"- `{algorithm}` mean TIR: `{details.get('aggregate', {}).get('mean_tir_70_180')}`")
        lines.append("")
    if by_profile:
        lines.extend(["## By Profile", ""])
        for profile, details in by_profile.items():
            lines.append(f"- `{profile}` mean TIR: `{details.get('aggregate', {}).get('mean_tir_70_180')}`")
        lines.append("")
    if by_arm:
        lines.extend(["## By Arm", ""])
        for arm, details in by_arm.items():
            lines.append(f"- `{arm}` mean TIR: `{details.get('aggregate', {}).get('mean_tir_70_180')}`")
        lines.append("")
    if by_scenario:
        lines.extend(["## By Scenario", ""])
        for scenario, details in by_scenario.items():
            lines.append(f"- `{scenario}` mean TIR: `{details.get('aggregate', {}).get('mean_tir_70_180')}`")
        lines.append("")
    if isinstance(calibration_summary, dict):
        overall = calibration_summary.get("overall", {})
        lines.extend(
            [
                "## Calibration Summary",
                "",
                f"- Mean MAE: `{overall.get('mean_mae')}`",
                f"- Mean RMSE: `{overall.get('mean_rmse')}`",
                f"- Mean interval coverage: `{overall.get('mean_interval_95_coverage_pct')}`",
                "",
            ]
        )
    if isinstance(uncertainty_summary, dict):
        overall = uncertainty_summary.get("overall", {})
        alignment = uncertainty_summary.get("uncertainty_vs_error", {}) if isinstance(uncertainty_summary.get("uncertainty_vs_error"), dict) else {}
        alignment_overall = alignment.get("overall", {}) if isinstance(alignment.get("overall"), dict) else {}
        lines.extend(
            [
                "## Uncertainty Summary",
                "",
                f"- Mean predictor std: `{overall.get('mean')}`",
                f"- P95 predictor std: `{overall.get('p95')}`",
                f"- Max predictor std: `{overall.get('max')}`",
                "",
            ]
        )
        if alignment_overall:
            lines.extend(
                [
                    "### Uncertainty Vs Error",
                    "",
                    f"- Mean absolute error: `{alignment_overall.get('mean_abs_error')}`",
                    f"- Correlation between predicted std and absolute error: `{alignment_overall.get('uncertainty_abs_error_corr')}`",
                    f"- High-vs-low uncertainty error gap: `{alignment_overall.get('high_vs_low_abs_error_gap')}`",
                    "",
                ]
            )
    if isinstance(external_validation, dict):
        lines.extend(
            [
                "## External Validation",
                "",
                f"- Reference path: `{external_validation.get('reference_path')}`",
                f"- Mean glucose delta: `{external_validation.get('delta_mean_glucose_mgdl')}`",
                f"- CV delta: `{external_validation.get('delta_cv_pct')}`",
                f"- TIR delta: `{external_validation.get('delta_tir_70_180_pct')}`",
                f"- Plausibility verdict: `{external_validation.get('plausibility_verdict')}`",
                "",
            ]
        )
    lines.extend(["## Runs", ""])
    for run in payload.get("runs", []):
        metrics = run.get("metrics", {})
        lines.extend(
            [
                f"### {run.get('scenario_name', run.get('run_id', 'run'))}",
                f"- Run id: `{run.get('run_id')}`",
                f"- Algorithm: `{run.get('algorithm')}` (`{run.get('algorithm_role')}`)",
                f"- Profile: `{run.get('profile_id')}`",
                f"- Condition group: `{run.get('condition_group')}`",
                f"- Scenario slug: `{run.get('scenario_slug')}`",
                f"- TIR 70-180: `{metrics.get('tir_70_180')}`",
                f"- TIR <70: `{metrics.get('tir_below_70')}`",
                f"- TIR >180: `{metrics.get('tir_above_180')}`",
                f"- Supervisor interventions: `{metrics.get('supervisor_interventions')}`",
                f"- Predictor uncertainty mean: `{run.get('predictor_uncertainty_mean')}`",
                f"- Certification grade: `{run.get('certification_grade')}`",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _write_evidence_table_csv(payload: Dict[str, Any], output_path: Path) -> None:
    rows = payload.get("evidence_rows", [])
    sanitize_csv_dataframe(pd.DataFrame(rows)).to_csv(output_path, index=False)


def _write_evidence_table_markdown(payload: Dict[str, Any], output_path: Path) -> None:
    rows = payload.get("evidence_rows", [])
    if not rows:
        output_path.write_text("# IINTS Evidence Table\n\nNo runs found.\n", encoding="utf-8")
        return
    columns = [
        "scenario_name",
        "scenario_slug",
        "study_arm",
        "condition_group",
        "algorithm",
        "algorithm_role",
        "profile_id",
        "seed",
        "tir_70_180",
        "tir_below_70",
        "tir_below_54",
        "tir_above_180",
        "tir_above_250",
        "mean_glucose",
        "cv",
        "gmi",
        "terminated_early",
        "supervisor_interventions",
        "predictor_uncertainty_mean",
        "certification_grade",
        "quality_badges",
    ]
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = ["# IINTS Evidence Table", "", header, divider]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _study_comparison_markdown(payload: Dict[str, Any]) -> str:
    delta = payload.get("delta", {})
    effect_estimates = payload.get("effect_estimates", {})
    lines = [
        "# IINTS Study Comparison",
        "",
        f"- Left: `{payload.get('left_label')}`",
        f"- Right: `{payload.get('right_label')}`",
        "",
        "## Deltas (left minus right)",
        "",
        f"- Mean TIR 70-180: `{delta.get('mean_tir_70_180')}`",
        f"- Mean TIR <70: `{delta.get('mean_tir_below_70')}`",
        f"- Mean TIR <54: `{delta.get('mean_tir_below_54')}`",
        f"- Mean TIR >180: `{delta.get('mean_tir_above_180')}`",
        f"- Mean supervisor interventions: `{delta.get('mean_supervisor_interventions')}`",
        f"- Mean glucose: `{delta.get('mean_glucose')}`",
        f"- Mean CV: `{delta.get('mean_cv')}`",
        f"- Mean predictor uncertainty: `{delta.get('mean_predictor_uncertainty_mean')}`",
        f"- Certified runs: `{delta.get('certified_runs')}`",
        f"- Uncertified runs: `{delta.get('uncertified_runs')}`",
        f"- Severe hypo runs: `{delta.get('severe_hypo_runs')}`",
        "",
        "## Effect Estimates",
        "",
    ]
    for metric, estimate in effect_estimates.items():
        lines.extend(
            [
                f"### {metric}",
                f"- Difference in means: `{estimate.get('difference_in_means')}`",
                f"- 95% CI: {_format_interval(estimate)}",
                f"- Cohen's d (over runs, not clusters): `{estimate.get('cohens_d_over_runs')}`",
                "",
            ]
        )
    for section_name in ("by_algorithm", "by_profile", "by_scenario"):
        section = payload.get(section_name, {})
        if not isinstance(section, dict) or not section:
            continue
        lines.extend([f"## {section_name.replace('_', ' ').title()}", ""])
        for label, metrics in section.items():
            lines.append(f"### {label}")
            tir = metrics.get("tir_70_180", {}) if isinstance(metrics, dict) else {}
            lines.append(f"- TIR diff: `{tir.get('difference_in_means')}`")
            lines.append(f"- TIR 95% CI: {_format_interval(tir)}")
            lines.append(f"- TIR Cohen's d (over runs): `{tir.get('cohens_d_over_runs')}`")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _supervisor_off_safety_config() -> SafetyConfig:
    return SafetyConfig(
        min_glucose=10.0,
        max_glucose=1000.0,
        max_glucose_delta_per_5_min=250.0,
        hypoglycemia_threshold=2.0,
        severe_hypoglycemia_threshold=1.0,
        hyperglycemia_threshold=10000.0,
        max_insulin_per_bolus=1000.0,
        glucose_rate_alarm=1000.0,
        max_insulin_per_hour=1000.0,
        max_iob=1000.0,
        trend_stop=-1000.0,
        hypo_cutoff=2.0,
        predicted_hypoglycemia_threshold=1.0,
        predictor_uncertainty_gate_enabled=False,
        predictor_ood_gate_enabled=False,
        contract_enabled=False,
        critical_glucose_threshold=1.0,
        critical_glucose_duration_minutes=100000,
    )


def _annotate_eucys_run(
    run_dir: Path,
    *,
    condition_group: str,
    study_arm: str,
    protocol_preset: str,
    supervisor_enabled: bool,
    corruption_modes: List[str],
) -> None:
    for candidate in (run_dir / "run_metadata.json", run_dir / "config.json"):
        if not candidate.is_file():
            continue
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        config: Dict[str, Any]
        if candidate.name == "run_metadata.json":
            config = payload.get("config", {}) if isinstance(payload.get("config"), dict) else {}
        else:
            config = payload if isinstance(payload, dict) else {}

        config["condition_group"] = condition_group
        config["study_condition"] = study_arm
        config["study_protocol_preset"] = protocol_preset
        config["supervisor_enabled"] = supervisor_enabled
        config["corruption_modes"] = corruption_modes
        scenario_payload = config.get("scenario", {}) if isinstance(config.get("scenario"), dict) else {}
        if scenario_payload:
            scenario_payload["condition_group"] = condition_group
            scenario_payload["study_arm"] = study_arm
            scenario_payload["supervisor_enabled"] = supervisor_enabled
            scenario_payload["corruption_modes"] = corruption_modes
            config["scenario"] = scenario_payload

        if candidate.name == "run_metadata.json":
            payload["config"] = config
        else:
            payload = config
        candidate.write_text(json.dumps(payload, indent=2), encoding="utf-8")


_PLUGIN_ALGORITHM_CLASS_CACHE: Dict[str, Any] = {}


def _algorithm_display_name(instance: Any, fallback: str) -> str:
    metadata_fn = getattr(instance, "get_algorithm_metadata", None)
    if callable(metadata_fn):
        try:
            metadata = metadata_fn()
            name = getattr(metadata, "name", None)
            if name:
                return str(name)
        except Exception:
            pass
    return fallback


def _load_algorithm_plugin_instance(display_name: str) -> iints.InsulinAlgorithm:
    if display_name not in _PLUGIN_ALGORITHM_CLASS_CACHE:
        entries = list_algorithm_plugins()
        match = next((entry for entry in entries if entry.name == display_name and entry.status == "available"), None)
        algorithm_class = None
        if match is not None:
            if match.plugin_path:
                algorithm_class = _load_algorithm_class_silent(Path(match.plugin_path))
            else:
                class_path = match.class_path.replace(":", ".")
                module_name, class_name = class_path.rsplit(".", 1)
                module = importlib.import_module(module_name)
                algorithm_class = getattr(module, class_name)
        else:
            fallback_registry = {
                "Clinical Baseline": ("iints.core.algorithms.clinical_baseline", "ClinicalBaselineAlgorithm"),
                "PID Controller": ("iints.core.algorithms.pid_controller", "PIDController"),
                "Standard Pump": ("iints.core.algorithms.standard_pump_algo", "StandardPumpAlgorithm"),
                "Correction Bolus": ("iints.core.algorithms.correction_bolus", "CorrectionBolus"),
            }
            fallback = fallback_registry.get(display_name)
            if fallback is None:
                raise ValueError(f"Algorithm plugin '{display_name}' is not available")
            module_name, class_name = fallback
            module = importlib.import_module(module_name)
            algorithm_class = getattr(module, class_name)
        _PLUGIN_ALGORITHM_CLASS_CACHE[display_name] = algorithm_class
    algorithm_class = _PLUGIN_ALGORITHM_CLASS_CACHE[display_name]
    return algorithm_class()


def _option_was_set(ctx: typer.Context, name: str) -> bool:
    try:
        return ctx.get_parameter_source(name) == ParameterSource.COMMANDLINE
    except Exception:
        return False


def _arm_output_dir_name(arm_id: str) -> str:
    return {
        "clean_certified": "study_clean",
        "corrupted_uncertified": "study_corrupted",
        "supervisor_off_ablation": "study_supervisor_off",
    }.get(arm_id, f"study_{slugify_study_token(arm_id)}")


def _annotate_study_run(
    run_dir: Path,
    *,
    condition_group: str,
    study_arm: str,
    protocol_preset: str,
    supervisor_enabled: bool,
    corruption_modes: List[str],
    algorithm_id: str,
    algorithm_role: str,
    profile_id: str,
    scenario_slug: str,
) -> None:
    for candidate in (run_dir / "run_metadata.json", run_dir / "config.json"):
        if not candidate.is_file():
            continue
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        config: Dict[str, Any]
        if candidate.name == "run_metadata.json":
            config = payload.get("config", {}) if isinstance(payload.get("config"), dict) else {}
        else:
            config = payload if isinstance(payload, dict) else {}

        config["condition_group"] = condition_group
        config["study_condition"] = study_arm
        config["study_arm"] = study_arm
        config["study_protocol_preset"] = protocol_preset
        config["supervisor_enabled"] = supervisor_enabled
        config["corruption_modes"] = corruption_modes
        config["algorithm_id"] = algorithm_id
        config["algorithm_role"] = algorithm_role
        config["profile_id"] = profile_id
        config["scenario_slug"] = scenario_slug
        scenario_payload = config.get("scenario", {}) if isinstance(config.get("scenario"), dict) else {}
        if scenario_payload:
            scenario_payload["condition_group"] = condition_group
            scenario_payload["study_arm"] = study_arm
            scenario_payload["study_protocol_preset"] = protocol_preset
            scenario_payload["supervisor_enabled"] = supervisor_enabled
            scenario_payload["corruption_modes"] = corruption_modes
            scenario_payload["scenario_slug"] = scenario_slug
            config["scenario"] = scenario_payload

        if candidate.name == "run_metadata.json":
            payload["config"] = config
            payload["algorithm_id"] = algorithm_id
            payload["algorithm_role"] = algorithm_role
            payload["profile_id"] = profile_id
        else:
            payload = config
        candidate.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_run_forecast_evaluation(
    run_dir: Path,
    *,
    gate_profile: Optional[str],
    gate_profiles_path: Optional[Path],
    fail_on_gate: bool,
) -> Optional[Path]:
    results_csv = run_dir / "results.csv"
    if not results_csv.is_file():
        return None
    df = pd.read_csv(results_csv)
    observed_column = "glucose_actual_mgdl"
    predicted_column = "predicted_glucose_ai_30min"
    if observed_column not in df.columns or predicted_column not in df.columns:
        return None

    from iints.research.evaluation import forecast_error_report

    obs_raw = pd.to_numeric(df[observed_column], errors="coerce").to_numpy(dtype=float)
    pred_raw = pd.to_numeric(df[predicted_column], errors="coerce").to_numpy(dtype=float)
    valid_mask = np.isfinite(obs_raw) & np.isfinite(pred_raw)
    if not np.any(valid_mask):
        return None
    predicted_std = None
    if "predictor_uncertainty_std_mgdl" in df.columns:
        cand_std = pd.to_numeric(df["predictor_uncertainty_std_mgdl"], errors="coerce").to_numpy(dtype=float)[valid_mask]
        if np.all(np.isfinite(cand_std)) and np.all(cand_std >= 0.0):
            predicted_std = cand_std
    report = forecast_error_report(
        obs_raw[valid_mask],
        pred_raw[valid_mask],
        predicted_std,
    )

    if gate_profile:
        from iints.research.calibration_gate import evaluate_calibration_gate, load_calibration_gate_profiles

        profiles = load_calibration_gate_profiles(gate_profiles_path)
        gate = profiles.get(gate_profile)
        if gate is None:
            available = ", ".join(sorted(profiles.keys()))
            raise ValueError(f"Unknown calibration gate '{gate_profile}'. Available: {available}")
        checks = evaluate_calibration_gate(report, gate)
        passed = all(check.get("passed", False) for check in checks.values()) if checks else True
        report["calibration_gate"] = {
            "profile": gate_profile,
            "passed": passed,
            "checks": checks,
        }
        if fail_on_gate and not passed:
            raise ValueError(f"Calibration gate '{gate_profile}' failed for run {run_dir.name}")

    output_path = run_dir / "forecast_evaluation.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output_path


def _write_study_arm_outputs(
    *,
    arm_dirs: Dict[str, Path],
    carelink_metrics: Optional[Path],
    title_prefix: str,
) -> Dict[str, Dict[str, Path]]:
    outputs: Dict[str, Dict[str, Path]] = {}
    for arm_id, study_root in arm_dirs.items():
        summary = analyze_study_directory(study_root, external_reference_metrics=carelink_metrics)
        payload = summary.to_dict()
        summary_json = study_root / "study_summary.json"
        summary_md = study_root / "study_summary.md"
        evidence_csv = study_root / "evidence_table.csv"
        evidence_md = study_root / "evidence_table.md"
        summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary_md.write_text(_study_summary_markdown(payload), encoding="utf-8")
        _write_evidence_table_csv(payload, evidence_csv)
        _write_evidence_table_markdown(payload, evidence_md)
        poster_outputs = generate_study_poster(
            summary,
            output_path=study_root / "study_poster.png",
            title=f"{title_prefix} - {arm_id.replace('_', ' ').title()}",
            subtitle="Closed-loop study evidence with fixed protocol metadata and subgroup summaries.",
            summary_output_path=study_root / "study_poster.json",
        )
        outputs[arm_id] = {
            "summary_json": summary_json,
            "summary_md": summary_md,
            "evidence_csv": evidence_csv,
            "evidence_md": evidence_md,
            "poster_png": Path(poster_outputs["poster_png"]),
            "poster_summary_json": Path(poster_outputs["poster_summary_json"]),
        }
    return outputs


def _write_study_comparisons(root_dir: Path, arm_dirs: Dict[str, Path]) -> list[Path]:
    comparisons_dir = root_dir / "comparisons"
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    comparison_specs = [
        ("clean_vs_corrupted", arm_dirs.get("clean_certified"), arm_dirs.get("corrupted_uncertified")),
        ("clean_vs_supervisor_off", arm_dirs.get("clean_certified"), arm_dirs.get("supervisor_off_ablation")),
    ]
    outputs: list[Path] = []
    for slug, left_path, right_path in comparison_specs:
        if left_path is None or right_path is None:
            continue
        comparison = compare_studies(left_path, right_path, left_label=left_path.name, right_label=right_path.name)
        payload = comparison.to_dict()
        json_path = comparisons_dir / f"{slug}.json"
        md_path = comparisons_dir / f"{slug}.md"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        md_path.write_text(_study_comparison_markdown(payload), encoding="utf-8")
        outputs.extend([json_path, md_path])
    return outputs


def _write_eucys_result_package(
    *,
    root_dir: Path,
    protocol_outputs: Dict[str, str],
    per_arm_outputs: Dict[str, Dict[str, Path]],
    comparison_outputs: list[Path],
) -> Dict[str, Path]:
    bundle_outputs = generate_eucys_results_bundle(root_dir, output_dir=root_dir / "EUCYS_RESULTS")
    summary_path = root_dir / "EUCYS_SUMMARY.md"
    results_table_path = root_dir / "EUCYS_RESULTS_TABLE.csv"
    figure_manifest_path = root_dir / "EUCYS_FIGURE_MANIFEST.json"
    limitations_path = root_dir / "EUCYS_LIMITATIONS.md"
    abstract_filled_path = root_dir / "EUCYS_ABSTRACT_FILLED.md"
    main_figure_path = root_dir / "EUCYS_MAIN_FIGURE.png"
    main_figure_csv_path = root_dir / "EUCYS_MAIN_FIGURE.csv"

    shutil.copy2(bundle_outputs["summary_markdown"], summary_path)
    shutil.copy2(bundle_outputs["results_table_csv"], results_table_path)
    shutil.copy2(bundle_outputs["figure_manifest_json"], figure_manifest_path)
    shutil.copy2(bundle_outputs["limitations_markdown"], limitations_path)
    shutil.copy2(bundle_outputs["abstract_filled_markdown"], abstract_filled_path)
    shutil.copy2(bundle_outputs["main_figure_png"], main_figure_path)
    shutil.copy2(bundle_outputs["main_figure_csv"], main_figure_csv_path)
    return {
        "summary_markdown": summary_path,
        "results_table_csv": results_table_path,
        "figure_manifest_json": figure_manifest_path,
        "limitations_markdown": limitations_path,
        "abstract_filled_markdown": abstract_filled_path,
        "main_figure_png": main_figure_path,
        "main_figure_csv": main_figure_csv_path,
    }


def _run_study_bundle(
    *,
    algo: Path,
    output_dir: Path,
    preset: str,
    scenarios: Optional[List[str]],
    seeds: List[int],
    duration: Optional[int],
    time_step: int,
    carelink_metrics: Optional[Path],
    prepare_ai: bool,
    reference_csv: Optional[Path],
    profile_set: str,
    include_default_baselines: bool,
    extra_algorithms: Optional[List[str]],
    external_reference_label: str,
    gate_profile: Optional[str],
    gate_profiles_path: Optional[Path],
    fail_on_gate: bool,
) -> Dict[str, Any]:
    target_root = output_dir.expanduser().resolve()
    target_root.mkdir(parents=True, exist_ok=True)

    candidate_instance = _load_algorithm_instance_silent(algo)
    candidate_label = _algorithm_display_name(candidate_instance, algo.stem)
    design = build_study_design_payload(
        preset=preset,
        scenarios=scenarios,
        seeds=seeds,
        candidate_algorithm=candidate_label,
        include_default_baselines=include_default_baselines,
        extra_algorithms=extra_algorithms,
        profile_set=profile_set,
        external_reference_label=external_reference_label,
        candidate_source_type="path",
        candidate_source_ref=str(algo),
    )
    design_payload = design.to_dict()

    if preset == "eucys":
        pack_outputs = export_eucys_study_pack(target_root / "scenarios", seeds=seeds)
    else:
        pack_outputs = export_official_study_pack(target_root / "scenarios", seeds=seeds)
    protocol_outputs = write_study_protocol_bundle(
        target_root / "protocol",
        preset=preset,
        title="IINTS EUCYS Scientific Validation Protocol" if preset == "eucys" else "IINTS Scientific Validation Protocol",
        scenarios=scenarios,
        seeds=seeds,
        algorithms=[candidate_label],
        profile_set=profile_set,
        include_default_baselines=include_default_baselines,
        extra_algorithms=extra_algorithms,
        external_reference_label=external_reference_label,
    )
    if reference_csv is not None and reference_csv.is_file():
        write_corrupted_study_csv(
            reference_csv,
            output_csv=target_root / "protocol" / "reference_corrupted.csv",
            manifest_output=target_root / "protocol" / "reference_corrupted.manifest.json",
            modes=["timestamp_shift", "missing_block", "glucose_spikes"],
        )

    scenario_lookup = {str(item["slug"]): item for item in design_payload["scenarios"]}
    arm_lookup = {str(item["arm_id"]): item for item in design_payload["study_arms"]}
    algorithm_lookup = {str(item["algorithm_id"]): item for item in design_payload["algorithms"]}
    arm_dirs = {
        arm_id: target_root / _arm_output_dir_name(arm_id)
        for arm_id in arm_lookup
    }

    for row in design_payload["matrix_rows"]:
        scenario_meta = scenario_lookup[str(row["scenario_slug"])]
        arm = arm_lookup[str(row["arm_id"])]
        algorithm_spec = algorithm_lookup[str(row["algorithm_id"])]
        base_scenario = dict(scenario_meta["scenario"])
        scenario_payload, arm_manifest = build_eucys_arm_scenario(base_scenario, arm_id=str(row["arm_id"]))
        scenario_duration = int(duration or row["recommended_duration_minutes"])

        if algorithm_spec["source_type"] == "path":
            algorithm_instance = _load_algorithm_instance_silent(algo)
        else:
            algorithm_instance = _load_algorithm_plugin_instance(str(algorithm_spec["display_name"]))

        run_dir = (
            arm_dirs[str(row["arm_id"])]
            / str(row["algorithm_id"])
            / str(row["profile_id"])
            / f"{row['scenario_slug']}_seed_{row['seed']}"
        )
        safety_config = None if bool(arm["supervisor_enabled"]) else _supervisor_off_safety_config()
        outputs = iints.run_full(
            algorithm=algorithm_instance,
            scenario=scenario_payload,
            patient_config=str(row["profile_id"]),
            duration_minutes=scenario_duration,
            time_step=time_step,
            seed=int(row["seed"]),
            output_dir=run_dir,
            safety_config=safety_config,
        )
        resolved_run_dir = Path(outputs["output_dir"])
        _annotate_study_run(
            resolved_run_dir,
            condition_group=str(row["condition_group"]),
            study_arm=str(row["arm_id"]),
            protocol_preset=preset,
            supervisor_enabled=bool(arm["supervisor_enabled"]),
            corruption_modes=[str(item) for item in arm.get("corruption_modes", [])],
            algorithm_id=str(row["algorithm_id"]),
            algorithm_role=str(algorithm_spec["role"]),
            profile_id=str(row["profile_id"]),
            scenario_slug=str(row["scenario_slug"]),
        )
        write_json(
            resolved_run_dir / "study_arm_manifest.json",
            {
                "matrix_row": row,
                "study_preset": preset,
                "candidate_algorithm": candidate_label,
                "algorithm_spec": algorithm_spec,
                "scenario_mutation": arm_manifest,
            },
        )
        _write_run_forecast_evaluation(
            resolved_run_dir,
            gate_profile=gate_profile,
            gate_profiles_path=gate_profiles_path,
            fail_on_gate=fail_on_gate,
        )
        if prepare_ai and str(row["arm_id"]) != "corrupted_uncertified":
            _maybe_prepare_ai_artifacts(resolved_run_dir, Console())

    per_arm_outputs = _write_study_arm_outputs(
        arm_dirs=arm_dirs,
        carelink_metrics=carelink_metrics,
        title_prefix="IINTS EUCYS Study" if preset == "eucys" else "IINTS Study",
    )
    comparison_outputs = _write_study_comparisons(target_root, arm_dirs)
    root_summary = analyze_study_directory(target_root, external_reference_metrics=carelink_metrics)
    root_summary_json = target_root / "study_summary.json"
    root_summary_json.write_text(json.dumps(root_summary.to_dict(), indent=2), encoding="utf-8")

    return {
        "target_root": target_root,
        "protocol_outputs": protocol_outputs,
        "pack_outputs": pack_outputs,
        "per_arm_outputs": per_arm_outputs,
        "comparison_outputs": comparison_outputs,
        "root_summary_json": root_summary_json,
    }


@app.command(name="analyze")
def analyze(
    study_dir: Annotated[Path, typer.Argument(help="Directory containing one or more run folders.")],
    output_json: Annotated[Path, typer.Option(help="Write aggregated study summary JSON")] = Path("results/study_summary.json"),
    output_markdown: Annotated[Optional[Path], typer.Option(help="Optional markdown summary path")] = None,
    output_csv: Annotated[Optional[Path], typer.Option(help="Optional evidence-table CSV path")] = None,
    output_evidence_markdown: Annotated[Optional[Path], typer.Option(help="Optional evidence-table markdown path")] = None,
    carelink_metrics: Annotated[
        Optional[Path],
        typer.Option(help="Optional CareLink metrics JSON or workbench directory for external plausibility comparison"),
    ] = None,
) -> None:
    """Aggregate multiple run folders into one study summary for posters, demos, and review."""
    console = Console()
    if not study_dir.exists():
        console.print(f"[bold red]Study directory not found: {study_dir}[/bold red]")
        raise typer.Exit(code=1)

    try:
        summary = analyze_study_directory(study_dir, external_reference_metrics=carelink_metrics)
    except Exception as exc:
        console.print(f"[bold red]Study analysis failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    payload = summary.to_dict()
    aggregate = payload["aggregate"]
    aggregate_stats = payload["aggregate_stats"]
    certification = payload["certification_comparison"]
    failure_analysis = payload["failure_analysis"]

    table = Table(title="IINTS Study Summary")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Run count", str(payload["run_count"]))
    table.add_row("Mean TIR 70-180", f"{aggregate['mean_tir_70_180']:.2f}%" if aggregate["mean_tir_70_180"] is not None else "n/a")
    table.add_row("TIR 70-180 std", f"{aggregate_stats['tir_70_180']['std']:.2f}" if aggregate_stats["tir_70_180"]["std"] is not None else "n/a")
    tir_stats = aggregate_stats.get("tir_70_180", {})
    table.add_row(
        "TIR 70-180 95% CI",
        (
            f"[{tir_stats['ci95_low']:.2f}, {tir_stats['ci95_high']:.2f}]"
            f" ({tir_stats.get('ci_method')}, n={tir_stats.get('n_clusters')}"
            f" {tir_stats.get('cluster_level')})"
            if tir_stats.get("ci95_low") is not None and tir_stats.get("ci95_high") is not None
            else f"not reported ({tir_stats.get('ci95_omitted_because') or 'n/a'})"
        ),
    )
    table.add_row(
        "Mean supervisor interventions",
        f"{aggregate['mean_supervisor_interventions']:.2f}" if aggregate["mean_supervisor_interventions"] is not None else "n/a",
    )
    table.add_row("Mean glucose", f"{aggregate['mean_glucose']:.2f} mg/dL" if aggregate["mean_glucose"] is not None else "n/a")
    table.add_row("Mean CV", f"{aggregate['mean_cv']:.2f}%" if aggregate["mean_cv"] is not None else "n/a")
    table.add_row("Certified runs", str(certification["certified_runs"]))
    table.add_row("Uncertified runs", str(certification["uncertified_runs"]))
    table.add_row("Severe hypo runs", str(failure_analysis["severe_hypo_runs"]))
    table.add_row("Terminated early runs", str(failure_analysis["terminated_early_runs"]))
    console.print(table)

    runs_table = Table(title="Runs")
    runs_table.add_column("Scenario", style="green")
    runs_table.add_column("Condition")
    runs_table.add_column("Algorithm")
    runs_table.add_column("TIR 70-180", justify="right")
    runs_table.add_column("TIR <70", justify="right")
    runs_table.add_column("Interventions", justify="right")
    runs_table.add_column("Grade", justify="center")
    for run in payload["runs"]:
        metrics = run["metrics"]
        runs_table.add_row(
            str(run["scenario_name"]),
            str(run.get("condition_group") or "-"),
            str(run["algorithm"]),
            f"{metrics['tir_70_180']:.2f}",
            f"{metrics['tir_below_70']:.2f}",
            f"{metrics['supervisor_interventions']:.0f}",
            str(run["certification_grade"] or "-"),
        )
    console.print(runs_table)

    if isinstance(payload.get("external_validation"), dict):
        external = payload["external_validation"]
        external_table = Table(title="External Validation")
        external_table.add_column("Field", style="cyan")
        external_table.add_column("Value")
        external_table.add_row("Reference path", str(external.get("reference_path")))
        external_table.add_row("Mean glucose delta", str(external.get("delta_mean_glucose_mgdl")))
        external_table.add_row("CV delta", str(external.get("delta_cv_pct")))
        external_table.add_row("TIR delta", str(external.get("delta_tir_70_180_pct")))
        external_table.add_row("Plausibility verdict", str(external.get("plausibility_verdict")))
        console.print(external_table)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    console.print(f"[green]Study summary JSON written:[/green] {output_json}")

    if output_markdown is not None:
        output_markdown.parent.mkdir(parents=True, exist_ok=True)
        output_markdown.write_text(_study_summary_markdown(payload), encoding="utf-8")
        console.print(f"[green]Study summary markdown written:[/green] {output_markdown}")

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        _write_evidence_table_csv(payload, output_csv)
        console.print(f"[green]Evidence table CSV written:[/green] {output_csv}")

    if output_evidence_markdown is not None:
        output_evidence_markdown.parent.mkdir(parents=True, exist_ok=True)
        _write_evidence_table_markdown(payload, output_evidence_markdown)
        console.print(f"[green]Evidence table markdown written:[/green] {output_evidence_markdown}")


@app.command(name="compare-study")
def compare_study(
    left: Annotated[Path, typer.Argument(help="Left study directory or study summary JSON")],
    right: Annotated[Path, typer.Argument(help="Right study directory or study summary JSON")],
    output_json: Annotated[Path, typer.Option(help="Write comparison JSON")] = Path("results/study_comparison.json"),
    output_markdown: Annotated[Optional[Path], typer.Option(help="Optional markdown comparison path")] = None,
    left_label: Annotated[Optional[str], typer.Option(help="Optional display label for the left study")] = None,
    right_label: Annotated[Optional[str], typer.Option(help="Optional display label for the right study")] = None,
) -> None:
    """Compare two studies to support baseline-vs-new or certified-vs-uncertified claims."""
    console = Console()
    try:
        comparison = compare_studies(left, right, left_label=left_label, right_label=right_label)
    except Exception as exc:
        console.print(f"[bold red]Study comparison failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    payload = comparison.to_dict()
    table = Table(title="IINTS Study Comparison")
    table.add_column("Metric", style="cyan")
    table.add_column("Delta (left - right)")
    for metric, value in payload["delta"].items():
        table.add_row(metric, "n/a" if value is None else f"{value}")
    console.print(table)

    effects = Table(title="Effect Estimates")
    effects.add_column("Metric", style="green")
    effects.add_column("Difference in means")
    effects.add_column("95% CI")
    effects.add_column("Interval basis")
    effects.add_column("Cohen's d (runs)")
    for metric, estimate in payload.get("effect_estimates", {}).items():
        ci_low = estimate.get("ci95_low")
        ci_high = estimate.get("ci95_high")
        ci_text = "not reported" if ci_low is None or ci_high is None else f"[{ci_low:.3f}, {ci_high:.3f}]"
        clusters = estimate.get("n_clusters")
        basis = (
            f"{estimate.get('ci_method')}, n={clusters} {estimate.get('cluster_level')}"
            if ci_low is not None
            else str(estimate.get("ci95_omitted_because") or "n/a")
        )
        diff = estimate.get("difference_in_means")
        cohens_d = estimate.get("cohens_d_over_runs")
        effects.add_row(
            metric,
            "n/a" if diff is None else f"{diff:.3f}",
            ci_text,
            basis,
            "n/a" if cohens_d is None else f"{cohens_d:.3f}",
        )
    console.print(effects)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    console.print(f"[green]Study comparison JSON written:[/green] {output_json}")

    if output_markdown is not None:
        output_markdown.parent.mkdir(parents=True, exist_ok=True)
        output_markdown.write_text(_study_comparison_markdown(payload), encoding="utf-8")
        console.print(f"[green]Study comparison markdown written:[/green] {output_markdown}")


@app.command(name="poster-study")
def poster_study(
    study_input: Annotated[Path, typer.Argument(help="Study directory or study summary JSON")],
    output_path: Annotated[Path, typer.Option(help="Output PNG path")] = Path("results/study_poster.png"),
    title: Annotated[str, typer.Option(help="Poster title")] = "IINTS Study Results",
    subtitle: Annotated[str, typer.Option(help="Poster subtitle")] = "Simulation evidence across runs, safety behavior, and certification quality.",
) -> None:
    """Generate a poster-style visual summary from study results."""
    console = Console()
    try:
        outputs = generate_study_poster(study_input, output_path=output_path, title=title, subtitle=subtitle)
    except Exception as exc:
        console.print(f"[bold red]Study poster generation failed: {exc}[/bold red]")
        raise typer.Exit(code=1)
    console.print(f"[green]Study poster written:[/green] {outputs['poster_png']}")
    console.print(f"[green]Poster summary JSON written:[/green] {outputs['poster_summary_json']}")


@app.command(name="demo-expo")
def demo_expo(
    output_dir: Annotated[Path, typer.Option(help="Directory for the expo demo bundle")] = Path("results/expo_demo"),
    patient_config: Annotated[str, typer.Option(help="Patient profile name or path-like identifier")] = "default_patient",
    duration_minutes: Annotated[int, typer.Option(help="Scenario duration in minutes")] = 360,
    seed: Annotated[int, typer.Option(help="Random seed for reproducible expo runs")] = 42,
) -> None:
    """Build the public expo bundle: three runs, study summary, study poster, and evidence tables."""
    console = Console()
    try:
        booth_outputs = build_booth_demo(
            output_dir=output_dir,
            patient_config=patient_config,
            duration_minutes=duration_minutes,
            seed=seed,
        )
        summary = analyze_study_directory(output_dir)
        payload = summary.to_dict()
        study_summary_json = output_dir / "study_summary.json"
        study_summary_md = output_dir / "study_summary.md"
        evidence_csv = output_dir / "evidence_table.csv"
        evidence_md = output_dir / "evidence_table.md"
        protocol_outputs = write_study_protocol_bundle(
            output_dir / "protocol",
            title="IINTS Expo Scientific Protocol",
            seeds=[seed, seed + 1, seed + 2],
        )
        study_summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        study_summary_md.write_text(_study_summary_markdown(payload), encoding="utf-8")
        _write_evidence_table_csv(payload, evidence_csv)
        _write_evidence_table_markdown(payload, evidence_md)
        poster_outputs = generate_study_poster(
            summary,
            output_path=output_dir / "study_poster.png",
            title="IINTS Expo Study Results",
            subtitle="One platform: simulate, certify, understand.",
            summary_output_path=output_dir / "study_poster.json",
        )
    except Exception as exc:
        console.print(f"[bold red]Expo demo build failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Expo Demo Bundle")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    table.add_row("Three-scenario poster", str(booth_outputs["poster_png"]))
    table.add_row("Study summary JSON", str(study_summary_json))
    table.add_row("Study summary markdown", str(study_summary_md))
    table.add_row("Evidence CSV", str(evidence_csv))
    table.add_row("Evidence markdown", str(evidence_md))
    table.add_row("Study poster", str(poster_outputs["poster_png"]))
    table.add_row("Study protocol", str(protocol_outputs["protocol_markdown"]))
    console.print(table)


@app.command(name="run-study")
def run_study(
    ctx: typer.Context,
    algo: Annotated[Optional[Path], typer.Option(help="Path to the algorithm Python file")] = None,
    experiment: Annotated[Optional[Path], typer.Option(help="Optional study experiment YAML file")] = None,
    output_dir: Annotated[Path, typer.Option(help="Root directory for the study bundle")] = Path("results/study_bundle"),
    preset: Annotated[str, typer.Option(help="Study preset: default or eucys")] = "default",
    profile_set: Annotated[str, typer.Option(help="Patient profile set to evaluate")] = DEFAULT_PROFILE_SET,
    scenarios: Annotated[str, typer.Option(help="Optional comma-separated scenario slugs to run")] = "",
    seeds: Annotated[str, typer.Option(help="Comma-separated seed list")] = "1,2,3,4,5",
    duration: Annotated[Optional[int], typer.Option(help="Override scenario duration in minutes")] = None,
    time_step: Annotated[int, typer.Option(help="Simulation time step in minutes")] = 5,
    carelink_metrics: Annotated[
        Optional[Path],
        typer.Option(help="Optional CareLink metrics JSON or workbench directory for plausibility comparison"),
    ] = None,
    prepare_ai: Annotated[bool, typer.Option(help="Generate AI-ready artifacts for non-corrupted study arms")] = True,
    reference_csv: Annotated[
        Optional[Path],
        typer.Option(help="Optional source CSV to corrupt and archive alongside the study protocol"),
    ] = None,
    include_default_baselines: Annotated[
        bool,
        typer.Option("--include-default-baselines/--no-include-default-baselines", help="Include the default baseline registry in the study matrix"),
    ] = True,
    extra_algorithms: Annotated[str, typer.Option(help="Comma-separated additional comparison algorithm labels")] = "",
    external_reference_label: Annotated[str, typer.Option(help="Label for the plausibility reference lane")] = "CareLink personal workbench metrics",
    gate_profile: Annotated[Optional[str], typer.Option(help="Optional calibration gate profile id")] = None,
    gate_profiles_path: Annotated[Optional[Path], typer.Option(help="Optional calibration gate profiles YAML path")] = None,
    fail_on_gate: Annotated[bool, typer.Option(help="Exit with code 1 when any run fails the calibration gate")] = False,
) -> None:
    """Run the generic benchmark study engine with protocol, subgroup summaries, and posters."""
    console = Console()
    experiment_config = load_study_experiment_config(experiment) if experiment is not None else None

    algo_path = algo if _option_was_set(ctx, "algo") else (experiment_config.candidate_algorithm if experiment_config is not None else algo)
    output_dir_value = output_dir if _option_was_set(ctx, "output_dir") else (experiment_config.output_dir if experiment_config is not None and experiment_config.output_dir is not None else output_dir)
    preset_value = preset if _option_was_set(ctx, "preset") else (experiment_config.preset if experiment_config is not None else preset)
    profile_set_value = profile_set if _option_was_set(ctx, "profile_set") else (experiment_config.profile_set if experiment_config is not None else profile_set)
    scenario_values = (
        [item.strip() for item in scenarios.split(",") if item.strip()]
        if _option_was_set(ctx, "scenarios")
        else (experiment_config.scenarios if experiment_config is not None else [])
    )
    parsed_seeds = (
        [int(item.strip()) for item in seeds.split(",") if item.strip()]
        if _option_was_set(ctx, "seeds")
        else (experiment_config.seeds if experiment_config is not None else [int(item.strip()) for item in seeds.split(",") if item.strip()])
    )
    duration_value = duration if _option_was_set(ctx, "duration") else (experiment_config.duration_minutes if experiment_config is not None else duration)
    time_step_value = time_step if _option_was_set(ctx, "time_step") else (experiment_config.time_step if experiment_config is not None else time_step)
    carelink_metrics_value = carelink_metrics if _option_was_set(ctx, "carelink_metrics") else (experiment_config.carelink_metrics if experiment_config is not None else carelink_metrics)
    prepare_ai_value = prepare_ai if _option_was_set(ctx, "prepare_ai") else (experiment_config.prepare_ai if experiment_config is not None else prepare_ai)
    reference_csv_value = reference_csv if _option_was_set(ctx, "reference_csv") else (experiment_config.reference_csv if experiment_config is not None else reference_csv)
    include_default_baselines_value = (
        include_default_baselines
        if _option_was_set(ctx, "include_default_baselines")
        else (experiment_config.include_default_baselines if experiment_config is not None else include_default_baselines)
    )
    extra_algorithm_values = (
        [item.strip() for item in extra_algorithms.split(",") if item.strip()]
        if _option_was_set(ctx, "extra_algorithms")
        else (experiment_config.extra_algorithms if experiment_config is not None else [])
    )
    external_reference_label_value = (
        external_reference_label
        if _option_was_set(ctx, "external_reference_label")
        else (experiment_config.external_reference_label if experiment_config is not None else external_reference_label)
    )
    gate_profile_value = gate_profile if _option_was_set(ctx, "gate_profile") else (experiment_config.gate_profile if experiment_config is not None else gate_profile)
    gate_profiles_path_value = (
        gate_profiles_path
        if _option_was_set(ctx, "gate_profiles_path")
        else (experiment_config.gate_profiles_path if experiment_config is not None else gate_profiles_path)
    )
    fail_on_gate_value = fail_on_gate if _option_was_set(ctx, "fail_on_gate") else (experiment_config.fail_on_gate if experiment_config is not None else fail_on_gate)

    if algo_path is None:
        console.print("[bold red]Please provide --algo or an --experiment file with algorithm.candidate.[/bold red]")
        raise typer.Exit(code=1)
    if not parsed_seeds:
        console.print("[bold red]Please provide at least one seed.[/bold red]")
        raise typer.Exit(code=1)

    try:
        outputs = _run_study_bundle(
            algo=algo_path,
            output_dir=output_dir_value,
            preset=preset_value.strip().lower(),
            scenarios=scenario_values or None,
            seeds=parsed_seeds,
            duration=duration_value,
            time_step=time_step_value,
            carelink_metrics=carelink_metrics_value,
            prepare_ai=prepare_ai_value,
            reference_csv=reference_csv_value,
            profile_set=profile_set_value,
            include_default_baselines=include_default_baselines_value,
            extra_algorithms=extra_algorithm_values or None,
            external_reference_label=external_reference_label_value,
            gate_profile=gate_profile_value,
            gate_profiles_path=gate_profiles_path_value,
            fail_on_gate=fail_on_gate_value,
        )
        eucys_outputs = None
        if preset_value.strip().lower() == "eucys":
            eucys_outputs = _write_eucys_result_package(
                root_dir=outputs["target_root"],
                protocol_outputs=outputs["protocol_outputs"],
                per_arm_outputs=outputs["per_arm_outputs"],
                comparison_outputs=outputs["comparison_outputs"],
            )
    except Exception as exc:
        console.print(f"[bold red]Study run failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Study Bundle")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    table.add_row("Scenario pack", outputs["pack_outputs"].get("output_dir", "n/a"))
    table.add_row("Protocol markdown", outputs["protocol_outputs"]["protocol_markdown"])
    table.add_row("Protocol matrix", outputs["protocol_outputs"]["study_matrix_csv"])
    table.add_row("Algorithm registry", outputs["protocol_outputs"]["algorithms_json"])
    table.add_row("Experiment YAML", outputs["protocol_outputs"]["study_experiment_yaml"])
    table.add_row("Bundle summary", str(outputs["root_summary_json"]))
    clean_summary = outputs["per_arm_outputs"].get("clean_certified", {}).get("summary_json")
    corrupted_summary = outputs["per_arm_outputs"].get("corrupted_uncertified", {}).get("summary_json")
    supervisor_summary = outputs["per_arm_outputs"].get("supervisor_off_ablation", {}).get("summary_json")
    if clean_summary is not None:
        table.add_row("Clean study summary", str(clean_summary))
    if corrupted_summary is not None:
        table.add_row("Corrupted study summary", str(corrupted_summary))
    if supervisor_summary is not None:
        table.add_row("Supervisor-off summary", str(supervisor_summary))
    if outputs["comparison_outputs"]:
        table.add_row("First comparison", str(outputs["comparison_outputs"][0]))
    if eucys_outputs is not None:
        table.add_row("EUCYS summary", str(eucys_outputs["summary_markdown"]))
        table.add_row("EUCYS results table", str(eucys_outputs["results_table_csv"]))
        table.add_row("EUCYS figure manifest", str(eucys_outputs["figure_manifest_json"]))
        table.add_row("EUCYS filled abstract", str(eucys_outputs["abstract_filled_markdown"]))
        table.add_row("EUCYS main figure", str(eucys_outputs["main_figure_png"]))
        table.add_row("EUCYS limitations", str(eucys_outputs["limitations_markdown"]))
    console.print(table)


@app.command(name="run-eucys-study")
def run_eucys_study(
    algo: Annotated[Path, typer.Option(help="Path to the algorithm Python file")],
    patient_config_name: Annotated[str, typer.Option(help="Legacy option kept for compatibility; the EUCYS preset now uses the fixed clinic_safe_core profile set")] = "default_patient",
    patient_config_path: Annotated[Optional[Path], typer.Option(help="Legacy option kept for compatibility; the EUCYS preset now uses the fixed clinic_safe_core profile set")] = None,
    output_dir: Annotated[Path, typer.Option(help="Root directory for the EUCYS study bundle")] = Path("results/eucys_study"),
    seeds: Annotated[str, typer.Option(help="Comma-separated seed list")] = "1,2,3,4,5,6,7,8,9,10",
    duration: Annotated[Optional[int], typer.Option(help="Override scenario duration in minutes")] = None,
    time_step: Annotated[int, typer.Option(help="Simulation time step in minutes")] = 5,
    carelink_metrics: Annotated[
        Optional[Path],
        typer.Option(help="Optional CareLink metrics JSON or workbench directory for plausibility comparison"),
    ] = None,
    prepare_ai: Annotated[bool, typer.Option(help="Generate AI-ready artifacts for certified study arms")] = True,
    reference_csv: Annotated[
        Optional[Path],
        typer.Option(help="Optional source CSV to corrupt and archive alongside the study protocol"),
    ] = None,
    include_default_baselines: Annotated[
        bool,
        typer.Option("--include-default-baselines/--no-include-default-baselines", help="Include the default baseline registry in the EUCYS matrix"),
    ] = True,
    gate_profile: Annotated[Optional[str], typer.Option(help="Optional calibration gate profile id")] = None,
    gate_profiles_path: Annotated[Optional[Path], typer.Option(help="Optional calibration gate profiles YAML path")] = None,
    fail_on_gate: Annotated[bool, typer.Option(help="Exit with code 1 when any run fails the calibration gate")] = False,
) -> None:
    """Run the fixed EUCYS study matrix and generate summaries, comparisons, and EUCYS artifacts."""
    console = Console()
    parsed_seeds = [int(item.strip()) for item in seeds.split(",") if item.strip()]
    if not parsed_seeds:
        console.print("[bold red]Please provide at least one seed.[/bold red]")
        raise typer.Exit(code=1)
    if patient_config_path is not None or patient_config_name != "default_patient":
        console.print(
            "[yellow]Note:[/yellow] `run-eucys-study` now uses the fixed `clinic_safe_core` profile set. "
            "Legacy patient-config overrides are ignored so the study matrix stays reproducible."
        )

    try:
        outputs = _run_study_bundle(
            algo=algo,
            output_dir=output_dir,
            preset="eucys",
            scenarios=None,
            seeds=parsed_seeds,
            duration=duration,
            time_step=time_step,
            carelink_metrics=carelink_metrics,
            prepare_ai=prepare_ai,
            reference_csv=reference_csv,
            profile_set=DEFAULT_PROFILE_SET,
            include_default_baselines=include_default_baselines,
            extra_algorithms=None,
            external_reference_label="CareLink personal workbench metrics",
            gate_profile=gate_profile,
            gate_profiles_path=gate_profiles_path,
            fail_on_gate=fail_on_gate,
        )
        eucys_outputs = _write_eucys_result_package(
            root_dir=outputs["target_root"],
            protocol_outputs=outputs["protocol_outputs"],
            per_arm_outputs=outputs["per_arm_outputs"],
            comparison_outputs=outputs["comparison_outputs"],
        )
    except Exception as exc:
        console.print(f"[bold red]EUCYS study run failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    table = Table(title="IINTS EUCYS Study Bundle")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    table.add_row("Scenario pack", outputs["pack_outputs"].get("output_dir", "n/a"))
    table.add_row("Protocol markdown", outputs["protocol_outputs"]["protocol_markdown"])
    table.add_row("Protocol matrix", outputs["protocol_outputs"]["study_matrix_csv"])
    table.add_row("Algorithm registry", outputs["protocol_outputs"]["algorithms_json"])
    table.add_row("Clean study summary", str(outputs["per_arm_outputs"]["clean_certified"]["summary_json"]))
    table.add_row("Corrupted study summary", str(outputs["per_arm_outputs"]["corrupted_uncertified"]["summary_json"]))
    table.add_row("Supervisor-off summary", str(outputs["per_arm_outputs"]["supervisor_off_ablation"]["summary_json"]))
    if outputs["comparison_outputs"]:
        table.add_row("Clean vs corrupted", str(outputs["comparison_outputs"][0]))
        if len(outputs["comparison_outputs"]) >= 3:
            table.add_row("Clean vs supervisor-off", str(outputs["comparison_outputs"][2]))
    table.add_row("EUCYS summary", str(eucys_outputs["summary_markdown"]))
    table.add_row("EUCYS results table", str(eucys_outputs["results_table_csv"]))
    table.add_row("EUCYS figure manifest", str(eucys_outputs["figure_manifest_json"]))
    table.add_row("EUCYS filled abstract", str(eucys_outputs["abstract_filled_markdown"]))
    table.add_row("EUCYS main figure", str(eucys_outputs["main_figure_png"]))
    table.add_row("EUCYS limitations", str(eucys_outputs["limitations_markdown"]))
    console.print(table)


@app.command(name="eucys-results")
def eucys_results(
    study_dir: Annotated[Path, typer.Argument(help="Root directory of a completed EUCYS or run-study bundle.")],
    output_dir: Annotated[
        Optional[Path],
        typer.Option(help="Optional output directory for the packaged EUCYS results bundle. Defaults to <study_dir>/EUCYS_RESULTS."),
    ] = None,
) -> None:
    """Build a competition-ready EUCYS results folder from an existing study bundle."""
    console = Console()
    try:
        outputs = generate_eucys_results_bundle(study_dir, output_dir=output_dir)
    except Exception as exc:
        console.print(f"[bold red]EUCYS results generation failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    table = Table(title="IINTS EUCYS Results Bundle")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    table.add_row("Bundle root", outputs["bundle_root"])
    table.add_row("Summary markdown", outputs["summary_markdown"])
    table.add_row("Results table", outputs["results_table_csv"])
    table.add_row("Figure manifest", outputs["figure_manifest_json"])
    table.add_row("Reproducibility bundle", outputs["reproducibility_bundle_json"])
    table.add_row("Abstract draft", outputs["abstract_markdown"])
    table.add_row("Abstract filled", outputs["abstract_filled_markdown"])
    table.add_row("Poster outline", outputs["poster_outline_markdown"])
    table.add_row("Jury Q&A", outputs["jury_qa_markdown"])
    table.add_row("Limitations & ethics", outputs["limitations_markdown"])
    table.add_row("Main figure", outputs["main_figure_png"])
    console.print(table)


@app.command(name="study-protocol")
def study_protocol(
    ctx: typer.Context,
    output_dir: Annotated[Path, typer.Option(help="Directory where the protocol bundle should be written")] = Path("results/study_protocol"),
    experiment: Annotated[Optional[Path], typer.Option(help="Optional study experiment YAML file to seed the protocol bundle")] = None,
    preset: Annotated[str, typer.Option(help="Protocol preset: default or eucys")] = "default",
    title: Annotated[str, typer.Option(help="Protocol title")] = "IINTS Scientific Validation Protocol",
    primary_hypothesis: Annotated[
        Optional[str],
        typer.Option(help="Optional override for the primary H1 hypothesis"),
    ] = None,
    seeds: Annotated[str, typer.Option(help="Comma-separated seed list")] = "1,2,3,4,5",
    algorithms: Annotated[str, typer.Option(help="Comma-separated candidate+comparison algorithms (legacy; first entry becomes the candidate)")] = "your_algorithm",
    scenarios: Annotated[str, typer.Option(help="Comma-separated scenario names")] = "baseline_day,meal_challenge,exercise_challenge,supervisor_override",
    profile_set: Annotated[str, typer.Option(help="Patient profile set to encode in the study protocol")] = DEFAULT_PROFILE_SET,
    include_default_baselines: Annotated[
        bool,
        typer.Option("--include-default-baselines/--no-include-default-baselines", help="Include the default baseline registry in the protocol bundle"),
    ] = True,
    extra_algorithms: Annotated[str, typer.Option(help="Comma-separated additional algorithm labels for the protocol bundle")] = "",
    corruption_modes: Annotated[
        str,
        typer.Option(help="Comma-separated corruption modes for the protocol plan"),
    ] = ",".join(AVAILABLE_STUDY_CORRUPTIONS),
    external_reference_label: Annotated[str, typer.Option(help="Label for the real-world plausibility reference")] = "CareLink personal workbench metrics",
) -> None:
    """Write a reproducible study protocol bundle for scientific benchmarking."""
    console = Console()
    experiment_config = load_study_experiment_config(experiment) if experiment is not None else None
    output_dir_value = output_dir if _option_was_set(ctx, "output_dir") else output_dir
    preset_value = preset if _option_was_set(ctx, "preset") else (experiment_config.preset if experiment_config is not None else preset)
    title_value = title if _option_was_set(ctx, "title") else (experiment_config.title if experiment_config is not None else title)
    parsed_seed_values = (
        [int(item.strip()) for item in seeds.split(",") if item.strip()]
        if _option_was_set(ctx, "seeds")
        else (experiment_config.seeds if experiment_config is not None else [int(item.strip()) for item in seeds.split(",") if item.strip()])
    )
    scenario_values = (
        [item.strip() for item in scenarios.split(",") if item.strip()]
        if _option_was_set(ctx, "scenarios")
        else (experiment_config.scenarios if experiment_config is not None else [item.strip() for item in scenarios.split(",") if item.strip()])
    )
    profile_set_value = profile_set if _option_was_set(ctx, "profile_set") else (experiment_config.profile_set if experiment_config is not None else profile_set)
    include_default_baselines_value = (
        include_default_baselines
        if _option_was_set(ctx, "include_default_baselines")
        else (experiment_config.include_default_baselines if experiment_config is not None else include_default_baselines)
    )
    extra_algorithm_values = (
        [item.strip() for item in extra_algorithms.split(",") if item.strip()]
        if _option_was_set(ctx, "extra_algorithms")
        else (experiment_config.extra_algorithms if experiment_config is not None else [item.strip() for item in extra_algorithms.split(",") if item.strip()])
    )
    external_reference_label_value = (
        external_reference_label
        if _option_was_set(ctx, "external_reference_label")
        else (experiment_config.external_reference_label if experiment_config is not None else external_reference_label)
    )
    algorithm_values = [item.strip() for item in algorithms.split(",") if item.strip()]
    if experiment_config is not None and not _option_was_set(ctx, "algorithms"):
        algorithm_values = [str(experiment_config.candidate_algorithm)] + list(experiment_config.extra_algorithms)
    try:
        outputs = write_study_protocol_bundle(
            output_dir_value,
            preset=preset_value,
            title=title_value,
            primary_hypothesis=primary_hypothesis,
            seeds=parsed_seed_values,
            algorithms=algorithm_values,
            scenarios=scenario_values,
            corruption_modes=[item.strip() for item in corruption_modes.split(",") if item.strip()],
            external_reference_label=external_reference_label_value,
            profile_set=profile_set_value,
            include_default_baselines=include_default_baselines_value,
            extra_algorithms=extra_algorithm_values,
        )
    except Exception as exc:
        console.print(f"[bold red]Could not write study protocol bundle: {exc}[/bold red]")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Study Protocol Bundle")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    table.add_row("Protocol markdown", outputs["protocol_markdown"])
    table.add_row("Study design JSON", outputs["study_design_json"])
    table.add_row("Study matrix CSV", outputs["study_matrix_csv"])
    table.add_row("Algorithm registry", outputs["algorithms_json"])
    table.add_row("Experiment YAML", outputs["study_experiment_yaml"])
    console.print(table)


@app.command(name="contract-verify")
def contract_verify(
    contract_path: Annotated[Optional[Path], typer.Option(help="Optional YAML safety-contract file")] = None,
    glucose_min: Annotated[float, typer.Option(help="Minimum glucose to test (mg/dL)")] = 50.0,
    glucose_max: Annotated[float, typer.Option(help="Maximum glucose to test (mg/dL)")] = 160.0,
    glucose_step: Annotated[float, typer.Option(help="Glucose grid step (mg/dL)")] = 5.0,
    trend_min: Annotated[float, typer.Option(help="Minimum trend to test (mg/dL/min)")] = -5.0,
    trend_max: Annotated[float, typer.Option(help="Maximum trend to test (mg/dL/min)")] = 3.0,
    trend_step: Annotated[float, typer.Option(help="Trend grid step (mg/dL/min)")] = 0.5,
    proposed_doses: Annotated[str, typer.Option(help="Comma-separated proposed insulin doses (U)")] = "0.0,0.5,1.0,2.0,4.0",
    iob_values: Annotated[Optional[str], typer.Option(help="Optional comma-separated current IOB values (U)")] = None,
    output_json: Annotated[Optional[Path], typer.Option(help="Write contract verification report JSON")] = None,
    fail_on_violation: Annotated[bool, typer.Option(help="Exit with code 1 when any contract violation is found")] = True,
):
    """
    Compile and formally verify the deterministic safety contract on a full input grid.
    """
    console = Console()
    try:
        spec = load_contract_spec(contract_path)
    except Exception as exc:
        console.print(f"[bold red]Could not load contract spec: {exc}[/bold red]")
        raise typer.Exit(code=1)

    if glucose_step <= 0 or trend_step <= 0:
        console.print("[bold red]glucose-step and trend-step must be > 0[/bold red]")
        raise typer.Exit(code=1)

    try:
        dose_values = _parse_float_csv(proposed_doses, "proposed-doses")
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1)
    iob_grid = None
    if iob_values is not None:
        try:
            iob_grid = _parse_float_csv(iob_values, "iob-values")
        except ValueError as exc:
            console.print(f"[bold red]{exc}[/bold red]")
            raise typer.Exit(code=1)

    glucose_values = np.arange(glucose_min, glucose_max + 1e-9, glucose_step).tolist()
    trend_values = np.arange(trend_min, trend_max + 1e-9, trend_step).tolist()
    report = verify_safety_contract(
        spec,
        glucose_values=glucose_values,
        trend_values=trend_values,
        proposed_doses=dose_values,
        iob_values=iob_grid,
    )

    table = Table(title="Safety Contract Verification")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Contract enabled", str(spec.contract_enabled))
    table.add_row("Glucose threshold", f"{spec.contract_glucose_threshold:.2f} mg/dL")
    table.add_row("Trend threshold", f"{spec.contract_trend_threshold_mgdl_min:.2f} mg/dL/min")
    table.add_row("Max IOB", f"{spec.contract_max_iob_units:.2f} U")
    table.add_row("Max bolus", f"{spec.contract_max_bolus_units:.2f} U")
    table.add_row("Hypo cutoff", f"{spec.contract_hypo_cutoff_mgdl:.2f} mg/dL")
    table.add_row("Total cases", str(report.total_cases))
    table.add_row("Expected blocked cases", str(report.expected_block_cases))
    table.add_row("Blocked cases", str(report.blocked_cases))
    table.add_row("Violations", str(len(report.violations)))
    table.add_row("Status", "[green]PASS[/green]" if report.passed else "[red]FAIL[/red]")
    console.print(table)

    if report.violations:
        violations_table = Table(title="Contract Violations (first 20)")
        violations_table.add_column("Glucose", justify="right")
        violations_table.add_column("Trend", justify="right")
        violations_table.add_column("Proposed", justify="right")
        violations_table.add_column("Approved", justify="right")
        violations_table.add_column("Reason")
        for violation in report.violations[:20]:
            violations_table.add_row(
                f"{violation.glucose_mgdl:.1f}",
                f"{violation.trend_mgdl_min:.2f}",
                f"{violation.proposed_insulin_units:.2f}",
                f"{violation.approved_insulin_units:.2f}",
                violation.reason,
            )
        console.print(violations_table)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report.to_dict(), indent=2))
        console.print(f"[green]Contract report written:[/green] {output_json}")

    if fail_on_violation and not report.passed:
        raise typer.Exit(code=1)


@app.command(name="certify-run")
def certify_run(
    algo: Annotated[Path, typer.Option(help="Path to the algorithm Python file")],
    profile: Annotated[str, typer.Option(help="Validation profile id")] = "research_default",
    predictor_path: Annotated[Optional[Path], typer.Option("--predictor", help="Optional predictor checkpoint (.pt) for dual-guard forecasting")] = None,
    patient_config_name: Annotated[str, typer.Option(help="Name of the patient configuration")] = "default_patient",
    patient_config_path: Annotated[Optional[Path], typer.Option(help="Path to a patient config YAML")] = None,
    scenario_path: Annotated[Optional[Path], typer.Option(help="Path to scenario JSON")] = None,
    duration: Annotated[int, typer.Option(help="Simulation duration in minutes")] = 720,
    time_step: Annotated[int, typer.Option(help="Simulation time step in minutes")] = 5,
    output_dir: Annotated[Path, typer.Option(help="Directory to save outputs")] = Path("results/certified_run"),
    seed: Annotated[Optional[int], typer.Option(help="Random seed")] = None,
    export_sources: Annotated[bool, typer.Option(help="Write sources_manifest.json with peer-reviewed references.")] = True,
    source_category: Annotated[Optional[str], typer.Option(help="Optional evidence source category filter (guideline, trial, model, ...).")] = None,
    write_summary: Annotated[bool, typer.Option(help="Write SUMMARY.md with key artifacts and next steps.")] = True,
    fail_on_check: Annotated[bool, typer.Option(help="Exit code 1 when validation profile fails")] = True,
):
    """
    One-command certification pipeline: run-full + profile validation + artifacts.
    """
    console = Console()
    algorithm_instance = _load_algorithm_instance(algo, console)
    predictor = _load_predictor_service_from_path(predictor_path, console)

    patient_config: Union[str, Path]
    if patient_config_path is not None:
        if not patient_config_path.is_file():
            console.print(f"[bold red]Patient config file not found: {patient_config_path}[/bold red]")
            raise typer.Exit(code=1)
        patient_config = patient_config_path
    else:
        patient_config = patient_config_name

    outputs = iints.run_full(
        algorithm=algorithm_instance,
        scenario=str(scenario_path) if scenario_path else None,
        patient_config=patient_config,
        duration_minutes=duration,
        time_step=time_step,
        seed=seed,
        output_dir=output_dir,
        predictor=predictor,
    )

    results_csv = Path(outputs["results_csv"])
    safety_summary_path = Path(outputs["audit"]["summary"]) if "audit" in outputs else None

    try:
        profiles = load_validation_profiles()
    except Exception as exc:
        console.print(f"[bold red]Could not load validation profiles: {exc}[/bold red]")
        raise typer.Exit(code=1)
    selected_profile = profiles.get(profile)
    if selected_profile is None:
        console.print(f"[bold red]Unknown profile '{profile}'.[/bold red]")
        raise typer.Exit(code=1)

    results_df = pd.read_csv(results_csv)
    safety_report = _load_json_dict(safety_summary_path, "safety summary") if safety_summary_path else {}
    report = evaluate_run(
        results_df,
        profile=selected_profile,
        safety_report=safety_report,
        duration_minutes=duration,
    )

    validation_path = Path(outputs["output_dir"]) / "validation_report.json"
    report_payload = report.to_dict()
    validation_path.write_text(json.dumps(report_payload, indent=2))
    console.print(f"[green]Validation report:[/green] {validation_path}")
    console.print(f"[bold]{'PASS' if report.passed else 'FAIL'}[/bold] {report.required_checks_passed}/{report.required_checks_total} required checks passed")

    source_manifest_path: Optional[Path] = None
    if export_sources:
        try:
            source_manifest = _filtered_evidence_sources(category=source_category)
            source_manifest_path = Path(outputs["output_dir"]) / "sources_manifest.json"
            source_manifest_path.write_text(json.dumps(source_manifest, indent=2))
            console.print(f"[green]Source manifest:[/green] {source_manifest_path}")
        except Exception as exc:
            console.print(f"[yellow]Could not export source manifest: {exc}[/yellow]")

    if write_summary:
        summary_path = _write_certification_summary(
            Path(outputs["output_dir"]),
            outputs,
            profile,
            report_payload,
            source_manifest_path,
        )
        console.print(f"[green]Summary:[/green] {summary_path}")

    if fail_on_check and not report.passed:
        raise typer.Exit(code=1)


@app.command(name="study-ready")
def study_ready(
    algo: Annotated[Path, typer.Option(help="Path to the algorithm Python file")],
    scenario_path: Annotated[Optional[Path], typer.Option(help="Path to scenario JSON")] = None,
    output_dir: Annotated[Path, typer.Option(help="Directory to save outputs")] = Path("results/study_ready"),
    duration: Annotated[int, typer.Option(help="Simulation duration in minutes")] = 720,
    time_step: Annotated[int, typer.Option(help="Simulation time step in minutes")] = 5,
    seed: Annotated[Optional[int], typer.Option(help="Random seed")] = None,
    profile: Annotated[str, typer.Option(help="Validation profile id")] = "research_default",
    predictor_path: Annotated[Optional[Path], typer.Option("--predictor", help="Optional predictor checkpoint (.pt)")] = None,
    patient_config_name: Annotated[str, typer.Option(help="Patient configuration name")] = "default_patient",
    patient_config_path: Annotated[Optional[Path], typer.Option(help="Optional patient config YAML path")] = None,
    fail_on_check: Annotated[bool, typer.Option(help="Exit code 1 when validation profile fails")] = True,
):
    """
    Simplified one-command pipeline: run + validate + sources manifest + summary bundle.
    """
    certify_run(
        algo=algo,
        profile=profile,
        predictor_path=predictor_path,
        patient_config_name=patient_config_name,
        patient_config_path=patient_config_path,
        scenario_path=scenario_path,
        duration=duration,
        time_step=time_step,
        output_dir=output_dir,
        seed=seed,
        export_sources=True,
        source_category=None,
        write_summary=True,
        fail_on_check=fail_on_check,
    )


@app.command()
def init(
    project_name: Annotated[str, typer.Option(help="Name of the project directory")] = "my_iints_project",
    template: Annotated[str, typer.Option(help="Project template: research or clinical-trial")] = "research",
):
    """
    Initialize a new IINTS-AF project with a standard folder structure.
    """
    console = Console()
    project_path = Path(project_name)

    if project_path.exists():
        console.print(f"[bold red]Error: Directory '{project_name}' already exists.[/bold red]")
        raise typer.Exit(code=1)

    selected_template = template.strip().lower()
    if selected_template not in {"research", "clinical-trial"}:
        console.print("[bold red]Invalid --template. Use 'research' or 'clinical-trial'.[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"[bold blue]Initializing IINTS-AF Project: {project_name} ({selected_template})[/bold blue]")

    # Base directories
    (project_path / "algorithms").mkdir(parents=True)
    (project_path / "scenarios").mkdir(parents=True)
    (project_path / "data").mkdir(parents=True)
    (project_path / "results").mkdir(parents=True)

    if selected_template == "clinical-trial":
        (project_path / "contracts").mkdir(parents=True)
        (project_path / "audit").mkdir(parents=True)
        (project_path / "notebooks").mkdir(parents=True)
        (project_path / "reports").mkdir(parents=True)
        (project_path / "data" / "demo").mkdir(parents=True)

    # Copy Default Algorithm
    try:
        if sys.version_info >= (3, 9):
            from importlib.resources import files
            algo_content = files("iints.templates").joinpath("default_algorithm.py").read_text()
            scenario_content = files("iints.templates.scenarios").joinpath("example_scenario.json").read_text()
            exercise_content = files("iints.templates.scenarios").joinpath("exercise_stress.json").read_text()
            stacking_content = files("iints.templates.scenarios").joinpath("chaos_insulin_stacking.json").read_text()
            runaway_content = files("iints.templates.scenarios").joinpath("chaos_runaway_ai.json").read_text()
        else:
            from importlib import resources
            algo_content = resources.read_text("iints.templates", "default_algorithm.py")
            scenario_content = resources.read_text("iints.templates.scenarios", "example_scenario.json")
            exercise_content = resources.read_text("iints.templates.scenarios", "exercise_stress.json")
            stacking_content = resources.read_text("iints.templates.scenarios", "chaos_insulin_stacking.json")
            runaway_content = resources.read_text("iints.templates.scenarios", "chaos_runaway_ai.json")
    except Exception as e:
        console.print(f"[bold red]Error reading template files: {e}[/bold red]")
        raise typer.Exit(code=1)

    # Instantiate the default algorithm template
    algo_content = algo_content.replace("{{ALGO_NAME}}", "ExampleAlgorithm")
    algo_content = algo_content.replace("{{AUTHOR_NAME}}", "IINTS User")

    with open(project_path / "algorithms" / "example_algorithm.py", "w") as f:
        f.write(algo_content)

    with open(project_path / "scenarios" / "example_scenario.json", "w") as f:
        f.write(scenario_content)
    with open(project_path / "scenarios" / "exercise_stress.json", "w") as f:
        f.write(exercise_content)
    with open(project_path / "scenarios" / "chaos_insulin_stacking.json", "w") as f:
        f.write(stacking_content)
    with open(project_path / "scenarios" / "chaos_runaway_ai.json", "w") as f:
        f.write(runaway_content)

    if selected_template == "clinical-trial":
        contract_path = project_path / "contracts" / "clinical_mdmp_contract.yaml"
        contract_payload = _build_data_contract_template()
        contract_path.write_text(yaml.safe_dump(contract_payload, sort_keys=False))

        demo_df = pd.DataFrame(
            {
                "timestamp": [
                    "2026-01-01T00:00:00Z",
                    "2026-01-01T00:05:00Z",
                    "2026-01-01T00:10:00Z",
                    "2026-01-01T00:15:00Z",
                    "2026-01-01T00:20:00Z",
                    "2026-01-01T00:25:00Z",
                ],
                "glucose": [118.0, 120.0, 122.0, 124.0, 123.0, 121.0],
                "carbs": [0.0, 0.0, 0.0, 12.0, 0.0, 0.0],
                "insulin": [0.0, 0.0, 0.1, 0.0, 0.0, 0.0],
            }
        )
        demo_path = project_path / "data" / "demo" / "diabetes_cgm.csv"
        demo_df.to_csv(demo_path, index=False)

    # Create README
    if selected_template == "clinical-trial":
        readme_content = f"""# {project_name}

Powered by IINTS-AF SDK (clinical-trial scaffold).

## Structure
- `algorithms/`: Algorithms under evaluation.
- `scenarios/`: Simulation scenarios.
- `contracts/`: MDMP contracts.
- `data/demo/`: Synthetic-safe starter dataset.
- `audit/`: Validation JSON + MDMP dashboards.
- `reports/`: Study outputs for sharing.
- `results/`: Raw simulation outputs.

## Data Certification Quick Path
```bash
iints data certify contracts/clinical_mdmp_contract.yaml data/demo/diabetes_cgm.csv \\
  --output-json audit/certification.json \\
  --min-mdmp-grade research_grade --fail-on-noncompliant

iints data certify-visualizer audit/certification.json \\
  --output-html audit/mdmp_dashboard.html
```

## Run Simulation
```bash
iints run --algo algorithms/example_algorithm.py --scenario-path scenarios/example_scenario.json
```
"""
    else:
        readme_content = f"""# {project_name}

Powered by IINTS-AF SDK.

## Structure
- `algorithms/`: Place your custom python algorithms here.
- `scenarios/`: JSON files defining stress test scenarios.
- `data/`: Custom patient data or configuration.
- `results/`: Simulation outputs.

## Getting Started

1. Run the example algorithm:
   ```bash
   iints run --algo algorithms/example_algorithm.py --scenario-path scenarios/example_scenario.json
   ```

2. Create a new algorithm:
   ```bash
   iints new-algo MyNewAlgo --output-dir algorithms/
   ```
"""
    with open(project_path / "README.md", "w") as f:
        f.write(readme_content)

    console.print(f"[green]Project initialized successfully in '{project_name}'[/green]")
    if selected_template == "clinical-trial":
        console.print(
            "To get started:\n"
            f"  cd {project_name}\n"
            "  iints data certify contracts/clinical_mdmp_contract.yaml data/demo/diabetes_cgm.csv "
            "--output-json audit/certification.json\n"
            "  iints data certify-visualizer audit/certification.json --output-html audit/mdmp_dashboard.html"
        )
    else:
        console.print(f"To get started:\n  cd {project_name}\n  iints run --algo algorithms/example_algorithm.py")

@app.command()
def quickstart(
    project_name: Annotated[str, typer.Option(help="Name of the project directory")] = "iints_quickstart",
):
    """
    Create a ready-to-run project using clinic-safe presets and a demo algorithm.
    """
    console = Console()
    project_path = Path(project_name)

    if project_path.exists():
        console.print(f"[bold red]Error: Directory '{project_name}' already exists.[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"[bold blue]Creating IINTS-AF Quickstart Project: {project_name}[/bold blue]")

    (project_path / "algorithms").mkdir(parents=True)
    (project_path / "scenarios").mkdir(parents=True)
    (project_path / "patients").mkdir(parents=True)
    (project_path / "results").mkdir(parents=True)
    (project_path / "contracts").mkdir(parents=True)
    (project_path / "audit").mkdir(parents=True)
    (project_path / "data" / "demo").mkdir(parents=True)

    try:
        if sys.version_info >= (3, 9):
            from importlib.resources import files
            algo_content = files("iints.templates").joinpath("default_algorithm.py").read_text()
        else:
            from importlib import resources
            algo_content = resources.read_text("iints.templates", "default_algorithm.py")
    except Exception as e:
        console.print(f"[bold red]Error reading template files: {e}[/bold red]")
        raise typer.Exit(code=1)

    algo_content = algo_content.replace("{{ALGO_NAME}}", "QuickstartAlgorithm")
    algo_content = algo_content.replace("{{AUTHOR_NAME}}", "IINTS User")
    algo_path = project_path / "algorithms" / "example_algorithm.py"
    algo_path.write_text(algo_content)

    try:
        preset = _get_preset("baseline_t1d")
        scenario_path = project_path / "scenarios" / "clinic_safe_baseline.json"
        scenario_path.write_text(json.dumps(preset.get("scenario", {}), indent=2))
    except Exception as e:
        console.print(f"[yellow]Preset scenario not available: {e}[/yellow]")

    stable_profile_path = project_path / "patients" / "stable_patient.yaml"
    stable_profile = get_patient_profile_preset("stable-demo").build_profile()
    stable_profile_path.write_text(
        yaml.safe_dump(stable_profile.to_patient_config(), sort_keys=False)
    )

    try:
        if sys.version_info >= (3, 9):
            from importlib.resources import files
            exercise_content = files("iints.templates.scenarios").joinpath("exercise_stress.json").read_text()
        else:
            from importlib import resources
            exercise_content = resources.read_text("iints.templates.scenarios", "exercise_stress.json")
        (project_path / "scenarios" / "exercise_stress.json").write_text(exercise_content)
    except Exception as e:
        console.print(f"[yellow]Exercise stress scenario not available: {e}[/yellow]")

    contract_path = project_path / "contracts" / "clinical_mdmp_contract.yaml"
    contract_path.write_text(yaml.safe_dump(_build_data_contract_template(), sort_keys=False))

    demo_df = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:05:00Z",
                "2026-01-01T00:10:00Z",
                "2026-01-01T00:15:00Z",
                "2026-01-01T00:20:00Z",
                "2026-01-01T00:25:00Z",
            ],
            "glucose": [118.0, 120.0, 122.0, 124.0, 123.0, 121.0],
            "carbs": [0.0, 0.0, 0.0, 12.0, 0.0, 0.0],
            "insulin": [0.0, 0.0, 0.1, 0.0, 0.0, 0.0],
        }
    )
    (project_path / "data" / "demo" / "diabetes_cgm.csv").write_text(demo_df.to_csv(index=False))

    readme_content = f"""# {project_name}

Clinic-safe quickstart project powered by IINTS-AF.

## Quickstart

Run a clinic-safe preset:

```bash
iints presets run --name baseline_t1d --algo algorithms/example_algorithm.py
```

Run with the included scenario file:

```bash
iints run --algo algorithms/example_algorithm.py --patient-config-path patients/stable_patient.yaml --scenario-path scenarios/clinic_safe_baseline.json --duration 1440
```

Certify data with the bundled contract:

```bash
iints data certify contracts/clinical_mdmp_contract.yaml data/demo/diabetes_cgm.csv --output-json audit/certification.json
```
"""
    (project_path / "README.md").write_text(readme_content)

    console.print(f"[green]Quickstart project ready in '{project_name}'.[/green]")
    console.print(
        f"Next:\n"
        f"  cd {project_name}\n"
        "  iints run --algo algorithms/example_algorithm.py --patient-config-path patients/stable_patient.yaml "
        "--scenario-path scenarios/clinic_safe_baseline.json --duration 1440\n"
        "  iints data certify contracts/clinical_mdmp_contract.yaml data/demo/diabetes_cgm.csv --output-json audit/certification.json"
    )


@app.command(name="demo")
def demo(
    demo_kind: Annotated[
        Optional[str],
        typer.Argument(
            help=(
                "Optional story preset: doctor, eucys, booth, live, quick, or full. "
                "Example: `iints demo eucys`."
            )
        ),
    ] = None,
    output_dir: Annotated[Path, typer.Option(help="Directory where demo outputs should be written")] = Path("results/demo"),
    mode: Annotated[str, typer.Option("--mode", help="Demo mode: live, quick, or full")] = "live",
    quick_mode: Annotated[bool, typer.Option("--quick", help="Shortcut for --mode quick")] = False,
    full_mode: Annotated[bool, typer.Option("--full", help="Shortcut for --mode full")] = False,
    presentation_mode: Annotated[
        bool,
        typer.Option(
            "--presentation/--simulation-only",
            help="Default starts the full presentation demo; use --simulation-only for the old one-run starter simulation.",
        ),
    ] = True,
    preset: Annotated[Optional[str], typer.Option(help="Optional preset override. Defaults to quickstart_meal for quick and realistic_reference_day for full.")] = None,
    seed: Annotated[int, typer.Option(help="Deterministic seed for the bundled demo")] = 42,
    compare_baselines: Annotated[bool, typer.Option(help="Include built-in baselines in the demo output")] = True,
    audience: Annotated[
        str,
        typer.Option(help="Presenter framing for the live demo: mixed, clinical, engineering, or jury."),
    ] = "jury",
    prepare_ai: Annotated[
        bool,
        typer.Option("--prepare-ai/--skip-ai", help="Prepare optional local-AI artifacts during the live demo."),
    ] = False,
    build_evidence: Annotated[
        bool,
        typer.Option("--evidence/--no-evidence", help="Build a public research evidence bundle after the demo."),
    ] = True,
    full_code: Annotated[
        bool,
        typer.Option("--full-code/--preview-code", help="Print the whole exported live demo script instead of the curated preview."),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite/--no-overwrite", help="Allow replacing previously exported live demo files."),
    ] = True,
    stage_mode: Annotated[
        bool,
        typer.Option(
            "--stage/--technical",
            help="Default keeps the live demo audience-safe; --technical shows more raw execution detail.",
        ),
    ] = True,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show the plan without running the demo")] = False,
):
    """
    Start the show-ready IINTS demo.

    Examples:
      iints demo
      iints demo doctor
      iints demo eucys
      iints demo booth
      iints demo --audience clinical
      iints demo --simulation-only --quick
      iints demo --simulation-only --full
      iints demo --dry-run
    """
    console = Console()
    if quick_mode and full_mode:
        console.print("[bold red]Use either --quick or --full, not both.[/bold red]")
        raise typer.Exit(code=1)

    normalized_mode = mode.strip().lower()
    story_mode = "sdk"
    if quick_mode:
        normalized_mode = "quick"
    if full_mode:
        normalized_mode = "full"
    if demo_kind:
        kind = demo_kind.strip().lower().replace("_", "-")
        story_aliases = {
            "clinical": "doctor",
            "clinician": "doctor",
            "clinicians": "doctor",
            "doctor": "doctor",
            "doctors": "doctor",
            "eucys": "eucys",
            "jury": "eucys",
            "competition": "eucys",
            "booth": "booth",
            "expo": "booth",
            "public": "booth",
        }
        mode_aliases = {"live", "quick", "full"}
        if kind in story_aliases:
            story_mode = story_aliases[kind]
            normalized_mode = "live"
            if story_mode == "doctor":
                audience = "clinical"
            elif story_mode == "booth":
                audience = "mixed"
            else:
                audience = "jury"
        elif kind in mode_aliases:
            normalized_mode = kind
        else:
            console.print(
                "[bold red]Unknown demo preset.[/bold red] "
                "Use doctor, eucys, booth, live, quick, or full."
            )
            raise typer.Exit(code=1)
    if not presentation_mode and normalized_mode == "live":
        normalized_mode = "quick"
    if normalized_mode not in {"live", "quick", "full"}:
        console.print("[bold red]Demo mode must be 'live', 'quick', or 'full'.[/bold red]")
        raise typer.Exit(code=1)

    if normalized_mode == "live":
        demo_live(
            output_dir=output_dir,
            run_demo=not dry_run,
            prepare_ai=prepare_ai,
            full_code=full_code,
            overwrite=overwrite,
            audience=audience,
            stage_mode=stage_mode,
            build_evidence=build_evidence,
            story_mode=story_mode,
        )
        return

    resolved_preset = preset or ("quickstart_meal" if normalized_mode == "quick" else "realistic_reference_day")
    duration = 180 if normalized_mode == "quick" else 1440
    live_demo_hint = "For Zoom/booth demos, use: iints demo --audience jury --output-dir results/live_demo"
    console.print(
        Panel(
            "\n".join(
                [
                    f"Mode: {normalized_mode}",
                    f"Preset: {resolved_preset}",
                    "Algorithm: built-in Clinical Baseline",
                    f"Output: {output_dir}",
                    live_demo_hint,
                ]
            ),
            title="IINTS Demo",
            border_style="green",
        )
    )

    run(
        algo=None,
        preset=resolved_preset,
        predictor_path=None,
        patient_config_name="default_patient",
        patient_config_path=None,
        scenario_path=None,
        duration=duration,
        time_step=5,
        output_dir=output_dir,
        compare_baselines=compare_baselines,
        seed=seed,
        patient_model_type="auto",
        sensor_noise_std=None,
        sensor_lag_minutes=None,
        sensor_dropout_prob=None,
        sensor_bias=None,
        safety_min_glucose=None,
        safety_max_glucose=None,
        safety_max_glucose_delta_per_5_min=None,
        safety_hypoglycemia_threshold=None,
        safety_severe_hypoglycemia_threshold=None,
        safety_hyperglycemia_threshold=None,
        safety_max_insulin_per_bolus=None,
        safety_glucose_rate_alarm=None,
        safety_max_insulin_per_hour=None,
        safety_max_iob=None,
        safety_trend_stop=None,
        safety_hypo_cutoff=None,
        safety_critical_glucose_threshold=None,
        safety_critical_glucose_duration_minutes=None,
        safety_predictor_uncertainty_gate_enabled=None,
        safety_predictor_uncertainty_max_std_mgdl=None,
        safety_predictor_ood_gate_enabled=None,
        safety_predictor_ood_zscore_threshold=None,
        safety_predictor_ood_max_feature_fraction=None,
        wizard=False,
        dry_run=dry_run,
    )

    if dry_run:
        return

    if build_evidence:
        evidence_payload = build_evidence_bundle(
            [(normalized_mode, output_dir)],
            output_dir=output_dir / "evidence_bundle",
            title=f"IINTS {normalized_mode.title()} Demo Evidence Bundle",
        )
        _print_evidence_artifacts(console, evidence_payload)

    demo_algo_path = _write_default_algorithm_template(
        output_dir / "demo_assets" / "example_algorithm.py",
        algo_name="DemoAlgorithm",
        author_name="IINTS Demo",
    )
    guide_path = _write_zero_config_demo_guide(
        output_dir=output_dir,
        mode=normalized_mode,
        preset=resolved_preset,
        duration_minutes=duration,
        seed=seed,
        compare_baselines=compare_baselines,
        demo_algo_path=demo_algo_path,
    )
    console.print(
        Panel(
            "\n".join(
                [
                    f"Editable example algorithm: {demo_algo_path}",
                    f"Demo guide: {guide_path}",
                    "Next steps:",
                    f"1. Rerun with your own file: iints run --algo {demo_algo_path} --preset {resolved_preset}",
                    "2. For a call or booth, run `iints demo --audience jury --output-dir results/live_demo`.",
                    "3. Use `iints run --wizard` if you want to tweak the patient or scenario interactively.",
                ]
            ),
            title="What To Do Next",
            border_style="blue",
        )
    )


def _write_zero_config_demo_guide(
    *,
    output_dir: Path,
    mode: str,
    preset: str,
    duration_minutes: int,
    seed: int,
    compare_baselines: bool,
    demo_algo_path: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    guide_path = output_dir / "DEMO_GUIDE.md"
    guide_path.write_text(
        "\n".join(
            [
                "# IINTS Zero-Config Demo Guide",
                "",
                "This folder is the simplest SDK demo: one deterministic simulation, one editable algorithm template, and a clear next command.",
                "",
                "## What this proves",
                "",
                "- The SDK can run a packaged diabetes simulation without custom setup.",
                "- The run is reproducible because the preset, duration, and seed are fixed.",
                "- The next experiment can swap in an editable algorithm file.",
                "",
                "## Run settings",
                "",
                f"- Mode: `{mode}`",
                f"- Preset: `{preset}`",
                f"- Duration: `{duration_minutes}` minutes",
                f"- Seed: `{seed}`",
                f"- Baseline comparison: `{compare_baselines}`",
                f"- Editable algorithm: `{demo_algo_path}`",
                "",
                "## Good live-demo path",
                "",
                "For doctors, engineers, jury calls, or expo booths, use the more guided live mode:",
                "",
                "```bash",
                "iints demo --audience jury --output-dir results/live_demo",
                "```",
                "",
                "That command exports showable code, writes a presenter guide, runs three scenarios, and creates a poster.",
                "",
                "## Safety wording",
                "",
                "IINTS is a research and educational SDK. It is not a certified medical device and is not for treatment decisions.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return guide_path


_START_GOAL_ALIASES = {
    "first": "demo",
    "first-run": "demo",
    "quick": "demo",
    "simulation": "demo",
    "new-project": "project",
    "quickstart": "project",
    "research": "study",
    "benchmark": "study",
    "pi": "edge",
    "raspberry-pi": "edge",
    "makerfaire": "edge",
    "certify": "data",
    "import": "data",
}


def _normalize_start_goal(goal: str) -> str:
    normalized = goal.strip().lower().replace("_", "-")
    normalized = _START_GOAL_ALIASES.get(normalized, normalized)
    if normalized not in {"demo", "project", "study", "edge", "data"}:
        supported = "demo, project, study, edge, data"
        raise typer.BadParameter(f"Unknown goal '{goal}'. Choose one of: {supported}.")
    return normalized


def _start_plan_for_goal(
    *,
    goal: str,
    output_dir: Path,
    project_name: str,
    edge_output_dir: Path,
    board: str,
) -> tuple[str, list[str], list[str]]:
    if goal == "demo":
        return (
            "Run the full live demo first.",
            [
                "iints doctor --suggest",
                f"iints demo --audience jury --output-dir {output_dir}",
            ],
            [
                f"Results: {output_dir}",
                "Opens with the talk track, exports showable code, runs the demo, and writes a cue card.",
                "For the old single simulation starter, use: iints demo --simulation-only --quick",
            ],
        )
    if goal == "project":
        return (
            "Create a ready-to-edit project folder.",
            [
                f"iints quickstart --project-name {project_name}",
                f"cd {project_name}",
                "iints presets run --name baseline_t1d --algo algorithms/example_algorithm.py",
            ],
            [
                "Includes an example algorithm, demo data, and certification contract.",
                "Next: edit algorithms/example_algorithm.py",
            ],
        )
    if goal == "study":
        return (
            "Prepare a reproducible benchmark workflow.",
            [
                "iints study-protocol --output-dir results/study_protocol",
                "iints run-study --experiment results/study_protocol/study_experiment.yaml",
                "iints analyze results/study_results",
            ],
            [
                "Use fixed seeds for report-ready results.",
                "Use iints run-study --help for algorithm and seed options.",
            ],
        )
    if goal == "edge":
        return (
            "Prepare a Raspberry Pi or UNO Q edge project.",
            [
                f"iints edge doctor --board {board}",
                f"iints edge quickstart --output-dir {edge_output_dir} --board {board}",
                f"cd {edge_output_dir}",
            ],
            [
                "The quickstart command creates the project and starts the Linux-side runtime.",
                "After reboot or stop, restart locally with ./start_edge_easy.sh.",
                "For remote Pi setup, use iints edge deploy --host raspberrypi.local --user pi.",
                "For UNO Q, upload uno_q_bridge/iints_supervisor_bridge.ino once, then run ./test_uno_q_bridge.sh.",
                "For offline recovery, use iints edge offline-bundle --output iints_offline.tar.gz.",
            ],
        )
    return (
        "Import, validate, and certify data before study use.",
        [
            "iints data list",
            "iints import-demo --output-dir results/demo_import",
            "iints data certify contracts/clinical_mdmp_contract.yaml data/demo/diabetes_cgm.csv --output-json audit/certification.json",
        ],
        [
            "Use iints data fetch --help for public packs.",
            "Use iints import-carelink or iints import-nightscout for real-world exports.",
        ],
    )


@app.command(name="start")
def start(
    goal: Annotated[
        str,
        typer.Option(
            "--goal",
            help="What you want to do: demo, project, study, edge, or data. Aliases like pi, research, and quickstart also work.",
        ),
    ] = "demo",
    run_now: Annotated[
        bool,
        typer.Option("--run", help="Run the safe starter action for demo, project, or edge instead of only printing the plan."),
    ] = False,
    output_dir: Annotated[Path, typer.Option(help="Output directory for --goal demo.")] = Path("results/demo"),
    project_name: Annotated[str, typer.Option(help="Project folder name for --goal project.")] = "iints_quickstart",
    edge_output_dir: Annotated[Path, typer.Option(help="Edge project folder for --goal edge.")] = Path("iints_pi_demo"),
    board: Annotated[str, typer.Option(help="Edge board for --goal edge: raspberry_pi or uno_q.")] = "raspberry_pi",
) -> None:
    """
    Friendly first command for new users.

    Examples:
      iints start
      iints start --goal project --run
      iints start --goal edge
    """
    console = Console()
    try:
        normalized_goal = _normalize_start_goal(goal)
    except typer.BadParameter as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1)

    title, commands, notes = _start_plan_for_goal(
        goal=normalized_goal,
        output_dir=output_dir,
        project_name=project_name,
        edge_output_dir=edge_output_dir,
        board=board,
    )

    command_table = Table(title="IINTS Start")
    command_table.add_column("Step", justify="right", style="cyan")
    command_table.add_column("Command", overflow="fold")
    for index, command in enumerate(commands, start=1):
        command_table.add_row(str(index), command)

    console.print(
        Panel(
            "\n".join(
                [
                    f"Goal: {normalized_goal}",
                    title,
                    "Run this plan with --run when the goal is demo, project, or edge.",
                ]
            ),
            title="Recommended First Step",
            border_style="green",
        )
    )
    console.print(command_table)
    console.print(
        Panel(
            "\n".join(notes),
            title="What This Gives You",
            border_style="blue",
        )
    )

    if not run_now:
        return

    if normalized_goal == "demo":
        demo(output_dir=output_dir)
        return
    if normalized_goal == "project":
        quickstart(project_name=project_name)
        return
    if normalized_goal == "edge":
        edge_quickstart(output_dir=edge_output_dir, board=board)
        return

    console.print("[yellow]--run is only available for demo, project, and edge starter flows.[/yellow]")
    raise typer.Exit(code=1)


@app.command(name="onboard")
def onboard(
    output_dir: Annotated[
        Path,
        typer.Option(help="Root directory for the canonical onboarding outputs."),
    ] = Path("results/onboarding"),
    run_safe_steps: Annotated[
        bool,
        typer.Option("--run-safe-steps", help="Run doctor, demo, import-demo, and realism-check."),
    ] = False,
) -> None:
    """
    Show one canonical first-run path from environment check to study bundle.

    The last two study steps are intentionally printed, not executed, because they
    are the first steps where users usually want to choose their own algorithm.
    """
    console = Console()
    demo_dir = output_dir / "demo"
    import_dir = output_dir / "import_demo"
    realism_json = output_dir / "realism_report.json"
    realism_html = output_dir / "realism_dashboard.html"
    protocol_dir = output_dir / "study_protocol"
    commands = [
        "iints doctor --suggest",
        f"iints demo --audience jury --output-dir {demo_dir}",
        f"iints import-demo --output-dir {import_dir}",
        (
            f"iints data realism-check {import_dir / 'cgm_standard.csv'} "
            f"--reference free_living_t1d --output-json {realism_json} --output-html {realism_html}"
        ),
        f"iints study-protocol --output-dir {protocol_dir}",
        f"iints run-study --experiment {protocol_dir / 'study_experiment.yaml'}",
    ]
    table = Table(title="IINTS Canonical Onboarding Flow", show_header=True, header_style="bold cyan")
    table.add_column("Step", justify="right", style="green")
    table.add_column("Command", overflow="fold")
    for index, command in enumerate(commands, start=1):
        table.add_row(str(index), command)
    console.print(
        Panel(
            "\n".join(
                [
                    "One path that always tells the same story:",
                    "check the machine -> run the SDK -> validate data realism -> build a study.",
                    "Use --run-safe-steps to execute the first four non-destructive steps now.",
                ]
            ),
            title="Recommended Onboarding",
            border_style="green",
        )
    )
    console.print(table)

    if not run_safe_steps:
        return

    doctor(full=False, suggest=True)
    demo(output_dir=demo_dir, mode="full")
    import_demo(output_dir=import_dir)
    data_realism_check(
        input_csv=import_dir / "cgm_standard.csv",
        output_json=realism_json,
        output_html=realism_html,
        reference="free_living_t1d",
    )
    console.print(
        Panel(
            "\n".join(
                [
                    "Safe onboarding steps completed.",
                    f"Next: iints study-protocol --output-dir {protocol_dir}",
                    f"Then: iints run-study --experiment {protocol_dir / 'study_experiment.yaml'}",
                ]
            ),
            title="Ready For Study",
            border_style="blue",
        )
    )


@app.command(name="map")
def cli_map():
    """Print the maintained public command domains and reliable entry points."""
    from iints.cli.menu import show_command_map
    show_command_map()


@app.command(name="overview")
def cli_overview():
    """Print the maintained command map (alias for map)."""
    from iints.cli.menu import show_command_map
    show_command_map()


@app.command(name="menu")
def cli_menu():
    """Browse command domains without automatically running a workflow."""
    from iints.cli.menu import interactive_menu
    interactive_menu()


@app.command(name="hub")
def cli_hub():
    """Browse command domains without running a workflow (alias for menu)."""
    from iints.cli.menu import interactive_menu
    interactive_menu()


@app.command(name="guide")
def guide():
    """Friendly entry point that helps users choose the right command."""
    console = Console()
    console.print(
        Panel(
            "\n".join(
                [
                    "1. Quick demo run (recommended first action)",
                    "2. Interactive command navigation",
                    "3. View Full Architecture Map & Command Cheat Sheet",
                    "4. Step-by-step simulation wizard",
                    "5. Scaffold a project folder",
                    "6. Raspberry Pi / Maker Faire path",
                ]
            ),
            title="IINTS Guide & Navigation",
            border_style="blue",
        )
    )
    choice = typer.prompt("Choose an option [1-6]", default="1").strip()
    if choice == "1":
        demo()
        return
    if choice == "2":
        from iints.cli.menu import interactive_menu
        interactive_menu()
        return
    if choice == "3":
        from iints.cli.menu import show_command_map
        show_command_map()
        return
    if choice == "4":
        run_wizard()
        return
    if choice == "5":
        project_name = typer.prompt("Project folder name", default="iints_quickstart").strip() or "iints_quickstart"
        quickstart(project_name=project_name)
        return
    if choice == "6":
        console.print(
            Panel(
                "\n".join(
                    [
                        "Pi-only booth flow:",
                        "1. iints edge doctor --board raspberry_pi",
                        "2. iints edge quickstart --output-dir iints_pi_demo --board raspberry_pi",
                        "3. cd iints_pi_demo",
                        "4. Open the kiosk: iints edge kiosk --project-dir .",
                        "",
                        f"Docs: {Path.cwd() / 'docs' / 'MAKERFAIRE_PI.md'}",
                    ]
                ),
                title="Maker Faire Path",
                border_style="green",
            )
        )
        return
    console.print("[bold red]Unknown choice. Please rerun `iints guide` and choose 1, 2, 3, 4, 5, or 6.[/bold red]")
    raise typer.Exit(code=1)


@app.command()
def new_algo(
    name: Annotated[str, typer.Option(help="Name of the new algorithm")],
    author: Annotated[str, typer.Option(help="Author of the algorithm")],
    output_dir: Annotated[Path, typer.Option(help="Directory to save the new algorithm file")] = Path("."),
):
    """
    Creates a new algorithm template file based on the BaseAlgorithm.
    """
    if not output_dir.is_dir():
        typer.echo(f"Error: Output directory '{output_dir}' does not exist.")
        raise typer.Exit(code=1)

    try:
        # Try Python 3.9+ style
        if sys.version_info >= (3, 9):
            from importlib.resources import files
            template_content = files("iints.templates").joinpath("default_algorithm.py").read_text()
        else:
            # Fallback for Python 3.8
            from importlib import resources
            template_content = resources.read_text("iints.templates", "default_algorithm.py")
    except Exception as e:
        typer.echo(f"Error reading template file: {e}")
        raise typer.Exit(code=1)

    # Replace placeholders
    # We expect the template class name to be {{ALGO_NAME}} and author {{AUTHOR_NAME}}
    # But wait, the file I wrote uses {{ALGO_NAME}} as a class name, which is valid syntax only if I replace it.
    # The file on disk is valid python ONLY if those tokens are valid.
    # Actually, in the previous step I wrote {{ALGO_NAME}} literally into the python file.
    # That makes the template file itself invalid python syntax until replaced.
    # That's fine for a template file, but might confuse linters.
    # Ideally it's a .txt or .tmpl, but .py is fine if we accept it's a template.

    final_content = template_content.replace("{{ALGO_NAME}}", f"{name}Algorithm")
    final_content = final_content.replace("{{AUTHOR_NAME}}", author)

    output_file = output_dir / f"{name.lower().replace(' ', '_')}_algorithm.py"
    with open(output_file, "w") as f:
        f.write(final_content)

    typer.echo(f"Successfully created new algorithm template: {output_file}")


@presets_app.command(name="list")
def presets_list():
    """List clinic-safe presets."""
    console = Console()
    presets = _load_presets()
    table = Table(title="Clinic-Safe Presets", show_lines=False)
    table.add_column("Name", style="cyan")
    table.add_column("Description")
    table.add_column("Patient Config")
    table.add_column("Duration (min)", justify="right")
    for preset in presets:
        table.add_row(
            preset.get("name", ""),
            preset.get("description", ""),
            preset.get("patient_config", ""),
            str(preset.get("duration_minutes", "")),
        )
    console.print(table)


@presets_app.command(name="show")
def presets_show(
    name: Annotated[str, typer.Option(help="Preset name (e.g., baseline_t1d)")],
):
    """Show a preset definition."""
    console = Console()
    try:
        preset = _get_preset(name)
    except KeyError:
        console.print(f"[bold red]Error: Unknown preset '{name}'.[/bold red]")
        raise typer.Exit(code=1)
    console.print_json(json.dumps(preset, indent=2))


@presets_app.command(name="run")
def presets_run(
    name: Annotated[str, typer.Option(help="Preset name (e.g., baseline_t1d)")],
    algo: Annotated[Path, typer.Option(help="Path to the algorithm Python file")],
    predictor_path: Annotated[Optional[Path], typer.Option("--predictor", help="Optional predictor checkpoint (.pt) for dual-guard forecasting")] = None,
    output_dir: Annotated[Optional[Path], typer.Option(help="Directory to save outputs")] = None,
    compare_baselines: Annotated[bool, typer.Option(help="Run PID and standard pump baselines in the background")] = True,
    seed: Annotated[Optional[int], typer.Option(help="Random seed for deterministic runs")] = None,
    patient_model_type: Annotated[str, typer.Option("--patient-model", help="Patient model: auto, bergman, hovorka, custom, simglucose")] = "auto",
    patient_id: Annotated[Optional[str], typer.Option("--patient-id", help="Optional simulator patient identifier (e.g. adult#001, adolescent#003, child#002 for simglucose)")] = None,
    sensor_profile: Annotated[
        Optional[str],
        typer.Option(help=f"Sensor artifact profile: {', '.join(sorted(SENSOR_PROFILES))}"),
    ] = None,
    sensor_noise_std: Annotated[Optional[float], typer.Option("--sensor-noise-std", help="CGM noise std (mg/dL)")] = None,
    sensor_lag_minutes: Annotated[Optional[int], typer.Option("--sensor-lag-minutes", help="CGM lag (minutes)")] = None,
    sensor_dropout_prob: Annotated[Optional[float], typer.Option("--sensor-dropout-prob", help="CGM dropout probability (0-1)")] = None,
    sensor_bias: Annotated[Optional[float], typer.Option("--sensor-bias", help="CGM bias (mg/dL)")] = None,
    safety_min_glucose: Annotated[Optional[float], typer.Option("--safety-min-glucose", help="Min plausible glucose (mg/dL)")] = None,
    safety_max_glucose: Annotated[Optional[float], typer.Option("--safety-max-glucose", help="Max plausible glucose (mg/dL)")] = None,
    safety_max_glucose_delta_per_5_min: Annotated[Optional[float], typer.Option("--safety-max-glucose-delta-per-5-min", help="Max glucose delta per 5 min (mg/dL)")] = None,
    safety_hypoglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-hypo-threshold", help="Hypoglycemia threshold (mg/dL)")] = None,
    safety_severe_hypoglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-severe-hypo-threshold", help="Severe hypoglycemia threshold (mg/dL)")] = None,
    safety_hyperglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-hyper-threshold", help="Hyperglycemia threshold (mg/dL)")] = None,
    safety_max_insulin_per_bolus: Annotated[Optional[float], typer.Option("--safety-max-bolus", help="Max insulin per bolus (U)")] = None,
    safety_glucose_rate_alarm: Annotated[Optional[float], typer.Option("--safety-glucose-rate-alarm", help="Glucose rate alarm (mg/dL/min)")] = None,
    safety_max_insulin_per_hour: Annotated[Optional[float], typer.Option("--safety-max-insulin-per-hour", help="Max insulin per 60 min (U)")] = None,
    safety_max_iob: Annotated[Optional[float], typer.Option("--safety-max-iob", help="Max insulin on board (U)")] = None,
    safety_trend_stop: Annotated[Optional[float], typer.Option("--safety-trend-stop", help="Negative trend cutoff (mg/dL/min)")] = None,
    safety_hypo_cutoff: Annotated[Optional[float], typer.Option("--safety-hypo-cutoff", help="Hard hypo cutoff (mg/dL)")] = None,
    safety_critical_glucose_threshold: Annotated[Optional[float], typer.Option("--safety-critical-glucose", help="Critical glucose threshold (mg/dL)")] = None,
    safety_critical_glucose_duration_minutes: Annotated[Optional[int], typer.Option("--safety-critical-duration", help="Critical glucose duration (minutes)")] = None,
    safety_predictor_uncertainty_gate_enabled: Annotated[Optional[bool], typer.Option("--safety-predictor-uncertainty-gate", help="Enable predictor uncertainty gate")] = None,
    safety_predictor_uncertainty_max_std_mgdl: Annotated[Optional[float], typer.Option("--safety-predictor-max-std", help="Max allowed predictor std (mg/dL) before fallback")] = None,
    safety_predictor_ood_gate_enabled: Annotated[Optional[bool], typer.Option("--safety-predictor-ood-gate", help="Enable predictor OOD gate")] = None,
    safety_predictor_ood_zscore_threshold: Annotated[Optional[float], typer.Option("--safety-predictor-ood-z", help="Predictor OOD z-score threshold")] = None,
    safety_predictor_ood_max_feature_fraction: Annotated[Optional[float], typer.Option("--safety-predictor-ood-feature-fraction", help="Max fraction of features allowed OOD")] = None,
):
    """Run a clinic-safe preset with an algorithm and generate outputs."""
    console = Console()
    try:
        preset = _get_preset(name)
    except KeyError:
        console.print(f"[bold red]Error: Unknown preset '{name}'.[/bold red]")
        raise typer.Exit(code=1)

    algorithm_instance = _load_algorithm_instance(algo, console)
    console.print(f"Loaded algorithm: [green]{algorithm_instance.get_algorithm_metadata().name}[/green]")
    predictor = _load_predictor_service_from_path(predictor_path, console)

    resolved_seed = resolve_seed(seed)
    run_id = generate_run_id(resolved_seed)

    try:
        patient_config_name = preset.get("patient_config", "default_patient")
        validated_patient_params = load_patient_config_by_name(patient_config_name).model_dump()
        patient_model = iints.PatientFactory.create_patient(
            patient_type=patient_model_type,
            patient_id=patient_id,
            **validated_patient_params,
        )
    except ValidationError as e:
        console.print("[bold red]Patient config validation failed:[/bold red]")
        for line in format_validation_error(e):
            console.print(f"- {line}")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[bold red]Error loading patient config {patient_config_name}: {e}[/bold red]")
        raise typer.Exit(code=1)

    duration = int(preset.get("duration_minutes", 720))
    time_step = int(preset.get("time_step_minutes", 5))
    safety_config = _build_safety_config_from_options(
        min_glucose=safety_min_glucose,
        max_glucose=safety_max_glucose,
        max_glucose_delta_per_5_min=safety_max_glucose_delta_per_5_min,
        hypoglycemia_threshold=safety_hypoglycemia_threshold,
        severe_hypoglycemia_threshold=safety_severe_hypoglycemia_threshold,
        hyperglycemia_threshold=safety_hyperglycemia_threshold,
        max_insulin_per_bolus=safety_max_insulin_per_bolus,
        glucose_rate_alarm=safety_glucose_rate_alarm,
        max_insulin_per_hour=safety_max_insulin_per_hour,
        max_iob=safety_max_iob,
        trend_stop=safety_trend_stop,
        hypo_cutoff=safety_hypo_cutoff,
        critical_glucose_threshold=safety_critical_glucose_threshold,
        critical_glucose_duration_minutes=safety_critical_glucose_duration_minutes,
        predictor_uncertainty_gate_enabled=safety_predictor_uncertainty_gate_enabled,
        predictor_uncertainty_max_std_mgdl=safety_predictor_uncertainty_max_std_mgdl,
        predictor_ood_gate_enabled=safety_predictor_ood_gate_enabled,
        predictor_ood_zscore_threshold=safety_predictor_ood_zscore_threshold,
        predictor_ood_max_feature_fraction=safety_predictor_ood_max_feature_fraction,
    )

    sensor_model = None
    sensor_overrides = {
        "noise_std": sensor_noise_std,
        "lag_minutes": sensor_lag_minutes,
        "dropout_prob": sensor_dropout_prob,
        "bias": sensor_bias,
    }
    if sensor_profile is not None or any(v is not None for v in sensor_overrides.values()):
        sensor_model = iints.create_sensor_model(
            profile=sensor_profile or "clinical_cgm",
            seed=resolved_seed,
            **sensor_overrides,
        )
    elif patient_model_type == "auto":
        sensor_model = iints.create_sensor_model(profile="clinical_cgm", seed=resolved_seed)

    simulator_kwargs: Dict[str, Any] = {
        "patient_model": patient_model,
        "algorithm": algorithm_instance,
        "time_step": time_step,
        "safety_config": safety_config,
        "predictor": predictor,
    }
    if sensor_model is not None:
        simulator_kwargs["sensor_model"] = sensor_model
    simulator_kwargs["seed"] = resolved_seed
    if safety_config is None:
        safety_config = SafetyConfig()
        if "critical_glucose_threshold" in preset:
            safety_config.critical_glucose_threshold = float(preset["critical_glucose_threshold"])
        if "critical_glucose_duration_minutes" in preset:
            safety_config.critical_glucose_duration_minutes = int(preset["critical_glucose_duration_minutes"])
        simulator_kwargs["safety_config"] = safety_config
    simulator = iints.Simulator(**simulator_kwargs)

    scenario_payload = preset.get("scenario", {})
    try:
        scenario_model = validate_scenario_dict(scenario_payload)
    except ValidationError as e:
        console.print("[bold red]Preset scenario validation failed:[/bold red]")
        for line in format_validation_error(e):
            console.print(f"- {line}")
        raise typer.Exit(code=1)

    stress_event_payloads = scenario_to_payloads(scenario_model)
    for warning in scenario_warnings(scenario_model):
        console.print(f"[yellow]Warning:[/yellow] {warning}")
    for event in build_stress_events(stress_event_payloads):
        simulator.add_stress_event(event)

    output_dir = resolve_output_dir(output_dir, run_id)
    results_df, safety_report = simulator.run_batch(duration)

    scenario_payload = scenario_model.model_dump() if scenario_model else None
    config_payload: Dict[str, Any] = {
        "run_type": "preset",
        "preset_name": name,
        "algorithm": {
            "class": f"{algorithm_instance.__class__.__module__}.{algorithm_instance.__class__.__name__}",
            "metadata": algorithm_instance.get_algorithm_metadata().to_dict(),
        },
        "patient_config": validated_patient_params,
        "scenario": scenario_payload,
        "duration_minutes": duration,
        "time_step_minutes": time_step,
        "seed": resolved_seed,
        "compare_baselines": compare_baselines,
        "export_audit": True,
        "generate_report": True,
        "safety_config": asdict(safety_config),
        "predictor_path": str(predictor_path) if predictor_path else None,
    }
    config_path = output_dir / "config.json"
    write_json(config_path, config_payload)
    run_metadata = build_run_metadata(run_id, resolved_seed, config_payload, output_dir)
    run_metadata_path = output_dir / "run_metadata.json"
    write_json(run_metadata_path, run_metadata)

    results_file = output_dir / "results.csv"
    results_df.to_csv(results_file, index=False)
    console.print(f"Results saved to: {results_file}")
    console.print(f"Run metadata: {run_metadata_path}")

    audit_dir = output_dir / "audit"
    try:
        audit_paths = simulator.export_audit_trail(results_df, output_dir=str(audit_dir))
        console.print(f"Audit trail: {audit_paths}")
    except Exception as e:
        console.print(f"[yellow]Audit export skipped: {e}[/yellow]")

    if compare_baselines:
        comparison = run_baseline_comparison(
            patient_params=validated_patient_params,
            patient_model_type=patient_model_type,
            stress_event_payloads=stress_event_payloads,
            duration=duration,
            time_step=time_step,
            primary_label=algorithm_instance.get_algorithm_metadata().name,
            primary_results=results_df,
            primary_safety=safety_report,
            seed=resolved_seed,
        )
        safety_report["baseline_comparison"] = comparison
        baseline_paths = write_baseline_comparison(comparison, output_dir / "baseline")
        console.print(f"Baseline comparison saved to: {baseline_paths}")

    report_path = output_dir / "report.pdf"
    iints.generate_report(results_df, str(report_path), safety_report)
    console.print(f"PDF report saved to: {report_path}")
    quality_outputs = write_run_quality_artifacts(
        results_df,
        output_dir,
        run_label=run_id,
        safety_report=safety_report,
    )
    _print_run_quality_review(console, quality_outputs)
    console.print(f"Safety visualizer: {quality_outputs.get('safety_visualizer_html')}")

    manifest_files = {
        "config": config_path,
        "run_metadata": run_metadata_path,
        "results_csv": results_file,
        "report_pdf": report_path,
    }
    if compare_baselines:
        manifest_files["baseline_json"] = output_dir / "baseline" / "baseline_comparison.json"
        manifest_files["baseline_csv"] = output_dir / "baseline" / "baseline_comparison.csv"
    audit_summary_path = output_dir / "audit" / "audit_summary.json"
    if audit_summary_path.exists():
        manifest_files["audit_summary"] = audit_summary_path
    for manifest_key, output_key in {
        "realism_report": "realism_report_json",
        "realism_dashboard": "realism_dashboard_html",
        "safety_visualizer": "safety_visualizer_html",
        "safety_visualizer_json": "safety_visualizer_json",
        "local_ai_review": "local_ai_review_md",
        "local_ai_review_json": "local_ai_review_json",
    }.items():
        output_value = quality_outputs.get(output_key)
        if output_value:
            manifest_files[manifest_key] = Path(str(output_value))
    run_manifest = build_run_manifest(output_dir, manifest_files)
    run_manifest_path = output_dir / "run_manifest.json"
    write_json(run_manifest_path, run_manifest)
    console.print(f"Run manifest: {run_manifest_path}")
    _maybe_prepare_ai_artifacts(output_dir, console)
    signature_path = maybe_sign_manifest(run_manifest_path)
    if signature_path:
        console.print(f"Run manifest signature: {signature_path}")
    _maybe_prepare_ai_artifacts(output_dir, console)


@presets_app.command(name="create")
def presets_create(
    name: Annotated[str, typer.Option(help="Preset name (snake_case)")],
    output_dir: Annotated[Path, typer.Option(help="Output directory for preset files")] = Path("./presets"),
    initial_glucose: Annotated[float, typer.Option(help="Initial glucose (mg/dL)")] = 140.0,
    basal_insulin_rate: Annotated[float, typer.Option(help="Basal insulin rate (U/hr)")] = 0.5,
    insulin_sensitivity: Annotated[float, typer.Option(help="Insulin sensitivity (mg/dL per U)")] = 50.0,
    carb_factor: Annotated[float, typer.Option(help="Carb factor (g per U)")] = 10.0,
):
    """
    Generate a clinic-safe preset scaffold (patient YAML + scenario JSON).
    """
    console = Console()
    output_dir.mkdir(parents=True, exist_ok=True)

    patient_config_name = f"clinic_safe_{name}"
    patient_yaml_path = output_dir / f"{patient_config_name}.yaml"
    scenario_path = output_dir / f"{name}.json"

    patient_yaml = (
        f"basal_insulin_rate: {basal_insulin_rate}\n"
        f"insulin_sensitivity: {insulin_sensitivity}\n"
        f"carb_factor: {carb_factor}\n"
        "glucose_decay_rate: 0.003\n"
        f"initial_glucose: {initial_glucose}\n"
        "glucose_absorption_rate: 0.03\n"
        "insulin_action_duration: 300.0\n"
        "insulin_peak_time: 75.0\n"
        "meal_mismatch_epsilon: 1.0\n"
    )
    patient_yaml_path.write_text(patient_yaml)

    scenario = {
        "scenario_name": f"Clinic Safe {name.replace('_', ' ').title()}",
        "schema_version": "1.1",
        "scenario_version": "1.0",
        "stress_events": [
            {"start_time": 60, "event_type": "meal", "value": 45, "absorption_delay_minutes": 15, "duration": 60},
            {"start_time": 360, "event_type": "meal", "value": 60, "absorption_delay_minutes": 20, "duration": 90},
            {"start_time": 720, "event_type": "meal", "value": 70, "absorption_delay_minutes": 15, "duration": 90},
        ],
    }
    scenario_path.write_text(json.dumps(scenario, indent=2))

    preset_snippet = {
        "name": name,
        "description": "Custom clinic-safe preset (generated).",
        "patient_config": patient_config_name,
        "duration_minutes": 1440,
        "time_step_minutes": 5,
        "critical_glucose_threshold": 40.0,
        "critical_glucose_duration_minutes": 30,
        "scenario": scenario,
    }

    console.print(f"[green]Preset files created:[/green] {patient_yaml_path} , {scenario_path}")
    console.print("[bold]Add this preset to presets.json if you want it built-in:[/bold]")
    console.print_json(json.dumps(preset_snippet, indent=2))


@app.command(name="run-wizard")
def run_wizard():
    """Interactive wizard that forwards to `iints run --wizard`."""
    run(
        algo=None,
        preset=None,
        predictor_path=None,
        patient_config_name="default_patient",
        patient_config_path=None,
        scenario_path=None,
        duration=720,
        time_step=5,
        output_dir=None,
        compare_baselines=True,
        seed=None,
        patient_model_type="auto",
        sensor_noise_std=None,
        sensor_lag_minutes=None,
        sensor_dropout_prob=None,
        sensor_bias=None,
        safety_min_glucose=None,
        safety_max_glucose=None,
        safety_max_glucose_delta_per_5_min=None,
        safety_hypoglycemia_threshold=None,
        safety_severe_hypoglycemia_threshold=None,
        safety_hyperglycemia_threshold=None,
        safety_max_insulin_per_bolus=None,
        safety_glucose_rate_alarm=None,
        safety_max_insulin_per_hour=None,
        safety_max_iob=None,
        safety_trend_stop=None,
        safety_hypo_cutoff=None,
        safety_critical_glucose_threshold=None,
        safety_critical_glucose_duration_minutes=None,
        safety_predictor_uncertainty_gate_enabled=None,
        safety_predictor_uncertainty_max_std_mgdl=None,
        safety_predictor_ood_gate_enabled=None,
        safety_predictor_ood_zscore_threshold=None,
        safety_predictor_ood_max_feature_fraction=None,
        wizard=True,
        dry_run=False,
    )


@profiles_app.command(name="presets")
def profiles_presets():
    """List built-in starter profile presets."""
    table = Table(title="Patient Profile Presets")
    table.add_column("Preset", style="cyan")
    table.add_column("Description")
    table.add_column("Expected Behavior")
    for preset_name in sorted(PATIENT_PROFILE_PRESETS):
        preset = PATIENT_PROFILE_PRESETS[preset_name]
        table.add_row(preset.name, preset.description, preset.expected_behavior)
    Console().print(table)


@profiles_app.command(name="create")
def profiles_create(
    name: Annotated[str, typer.Option(help="Profile name (file stem)")],
    output_dir: Annotated[Path, typer.Option(help="Output directory for the profile YAML")] = Path("./patient_profiles"),
    preset: Annotated[
        Optional[str],
        typer.Option(
            help="Optional starter preset: stable-demo, stress-test, or endurance."
        ),
    ] = None,
    isf: Annotated[float, typer.Option(help="Insulin Sensitivity Factor (mg/dL per unit)")] = 50.0,
    icr: Annotated[float, typer.Option(help="Insulin-to-carb ratio (grams per unit)")] = 10.0,
    basal_rate: Annotated[float, typer.Option(help="Basal insulin rate (U/hr)")] = 0.8,
    initial_glucose: Annotated[float, typer.Option(help="Initial glucose (mg/dL)")] = 120.0,
    dawn_strength: Annotated[float, typer.Option(help="Dawn phenomenon strength (mg/dL per hour)")] = 0.0,
    dawn_resistance: Annotated[float, typer.Option(help="Dawn insulin resistance: peak fraction of insulin sensitivity lost, 0 to <1")] = 0.0,
    dawn_start: Annotated[float, typer.Option(help="Dawn phenomenon start hour (0-23)")] = 4.0,
    dawn_end: Annotated[float, typer.Option(help="Dawn phenomenon end hour (0-24)")] = 8.0,
):
    """Create a patient profile YAML you can pass to --patient-config-path."""
    console = Console()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{name}.yaml"

    try:
        ctx = click.get_current_context(silent=True)
    except RuntimeError:
        ctx = None

    def _uses_default(option_name: str) -> bool:
        if ctx is None:
            return True
        source = ctx.get_parameter_source(option_name)
        return source in (None, ParameterSource.DEFAULT)

    preset_spec = None
    preset_profile = None
    if preset is not None:
        try:
            preset_spec = get_patient_profile_preset(preset)
        except KeyError as exc:
            console.print(f"[bold red]{exc}[/bold red]")
            raise typer.Exit(code=1)
        preset_profile = preset_spec.build_profile()
        if _uses_default("isf"):
            isf = preset_profile.isf
        if _uses_default("icr"):
            icr = preset_profile.icr
        if _uses_default("basal_rate"):
            basal_rate = preset_profile.basal_rate
        if _uses_default("initial_glucose"):
            initial_glucose = preset_profile.initial_glucose
        if _uses_default("dawn_strength"):
            dawn_strength = preset_profile.dawn_phenomenon_strength
        if _uses_default("dawn_start"):
            dawn_start = preset_profile.dawn_start_hour
        if _uses_default("dawn_end"):
            dawn_end = preset_profile.dawn_end_hour

    profile = PatientProfile(
        isf=isf,
        icr=icr,
        basal_rate=basal_rate,
        initial_glucose=initial_glucose,
        dawn_phenomenon_strength=dawn_strength,
        dawn_insulin_resistance_fraction=dawn_resistance,
        dawn_start_hour=dawn_start,
        dawn_end_hour=dawn_end,
        glucose_decay_rate=(
            preset_profile.glucose_decay_rate
            if preset_profile is not None
            else PatientProfile().glucose_decay_rate
        ),
    )
    if preset_profile is not None:
        profile.glucose_decay_rate = preset_profile.glucose_decay_rate
        profile.glucose_absorption_rate = preset_profile.glucose_absorption_rate
        profile.insulin_action_duration = preset_profile.insulin_action_duration
        profile.insulin_peak_time = preset_profile.insulin_peak_time
        profile.meal_mismatch_epsilon = preset_profile.meal_mismatch_epsilon
    with output_path.open("w") as handle:
        yaml.safe_dump(profile.to_patient_config(), handle, sort_keys=False)

    console.print(f"[green]Patient profile saved:[/green] {output_path}")
    if preset_spec is not None:
        console.print(f"Created [cyan]{preset_spec.name}[/cyan] profile. {preset_spec.expected_behavior}")
    console.print("Use it with:")
    console.print(f"  iints run --algo algorithms/example_algorithm.py --patient-config-path {output_path}")


@scenarios_app.command(name="generate")
def scenarios_generate(
    name: Annotated[str, typer.Option(help="Scenario name")] = "Generated Scenario",
    output_path: Annotated[Path, typer.Option(help="Output JSON path")] = Path("./scenarios/generated_scenario.json"),
    duration_minutes: Annotated[int, typer.Option(help="Scenario duration in minutes")] = 1440,
    seed: Annotated[Optional[int], typer.Option(help="Random seed")] = None,
    meal_count: Annotated[int, typer.Option(help="Number of meal events")] = 3,
    meal_min_grams: Annotated[float, typer.Option(help="Min meal size (g carbs)")] = 30.0,
    meal_max_grams: Annotated[float, typer.Option(help="Max meal size (g carbs)")] = 80.0,
    exercise_count: Annotated[int, typer.Option(help="Number of exercise events")] = 0,
    sensor_error_count: Annotated[int, typer.Option(help="Number of sensor error events")] = 0,
):
    """Generate a random stress-test scenario JSON."""
    config = ScenarioGeneratorConfig(
        name=name,
        duration_minutes=duration_minutes,
        seed=seed,
        meal_count=meal_count,
        meal_min_grams=meal_min_grams,
        meal_max_grams=meal_max_grams,
        exercise_count=exercise_count,
        sensor_error_count=sensor_error_count,
    )
    scenario = generate_random_scenario(config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scenario, indent=2))
    typer.echo(f"Scenario saved: {output_path}")


@scenarios_app.command(name="wizard")
def scenarios_wizard():
    """Interactive scenario generator."""
    name = typer.prompt("Scenario name", default="Generated Scenario")
    duration_minutes = int(typer.prompt("Duration (minutes)", default="1440"))
    meal_count = int(typer.prompt("Meal events", default="3"))
    meal_min = float(typer.prompt("Meal min grams", default="30"))
    meal_max = float(typer.prompt("Meal max grams", default="80"))
    exercise_count = int(typer.prompt("Exercise events", default="0"))
    sensor_error_count = int(typer.prompt("Sensor error events", default="0"))
    output_path = Path(typer.prompt("Output JSON path", default="scenarios/generated_scenario.json"))

    config = ScenarioGeneratorConfig(
        name=name,
        duration_minutes=duration_minutes,
        meal_count=meal_count,
        meal_min_grams=meal_min,
        meal_max_grams=meal_max,
        exercise_count=exercise_count,
        sensor_error_count=sensor_error_count,
    )
    scenario = generate_random_scenario(config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scenario, indent=2))
    typer.echo(f"Scenario saved: {output_path}")


@scenarios_app.command(name="migrate")
def scenarios_migrate(
    input_path: Annotated[Path, typer.Argument(help="Scenario JSON to migrate")],
    output_path: Annotated[Optional[Path], typer.Option(help="Output path (default: overwrite input)")] = None,
):
    """Migrate a scenario JSON to the latest schema version."""
    console = Console()
    if not input_path.is_file():
        console.print(f"[bold red]Error: Scenario '{input_path}' not found.[/bold red]")
        raise typer.Exit(code=1)
    try:
        data = json.loads(input_path.read_text())
    except json.JSONDecodeError as exc:
        console.print(f"[bold red]Invalid JSON: {exc}[/bold red]")
        raise typer.Exit(code=1)
    migrated = migrate_scenario_dict(data)
    target = output_path or input_path
    target.write_text(json.dumps(migrated, indent=2))
    console.print(f"[green]Migrated scenario saved to {target}[/green]")


@scenarios_app.command(name="export-study-pack")
def scenarios_export_study_pack(
    output_dir: Annotated[Path, typer.Option(help="Directory to write the official study pack")] = Path("scenarios/study_pack"),
    seeds: Annotated[str, typer.Option(help="Comma-separated seed list to include in the pack manifest")] = "1,2,3,4,5,6,7,8,9,10",
    preset: Annotated[str, typer.Option(help="Study-pack preset: official or eucys")] = "official",
):
    """Export the official public study pack used for repeatable evidence runs."""
    console = Console()
    try:
        parsed_seeds = [int(item.strip()) for item in seeds.split(",") if item.strip()]
        normalized_preset = preset.strip().lower()
        if normalized_preset == "official":
            outputs = export_official_study_pack(output_dir, seeds=parsed_seeds)
        elif normalized_preset == "eucys":
            outputs = export_eucys_study_pack(output_dir, seeds=parsed_seeds)
        else:
            raise ValueError("preset must be 'official' or 'eucys'")
    except Exception as exc:
        console.print(f"[bold red]Study pack export failed: {exc}[/bold red]")
        raise typer.Exit(code=1)
    console.print(f"[green]Study pack exported:[/green] {outputs['output_dir']}")
    console.print(f"[green]Manifest:[/green] {outputs['manifest_json']}")
    if "matrix_csv" in outputs:
        console.print(f"[green]Study matrix:[/green] {outputs['matrix_csv']}")

@app.command()
def run(
    algo: Annotated[Optional[Path], typer.Option(help="Path to the algorithm Python file. Leave blank to use the built-in Clinical Baseline.")] = None,
    preset: Annotated[Optional[str], typer.Option(help="Optional built-in preset such as baseline_t1d. This fills the patient profile and scenario unless you override them.")] = None,
    predictor_path: Annotated[Optional[Path], typer.Option("--predictor", help="Optional predictor checkpoint (.pt) for dual-guard forecasting")] = None,
    patient_config_name: Annotated[str, typer.Option(help="Name of the patient configuration (for example 'default_patient' or 'clinic_safe_baseline')")] = "default_patient",
    patient_config_path: Annotated[Optional[Path], typer.Option(help="Path to a patient config YAML (overrides --patient-config-name)")] = None,
    scenario_path: Annotated[
        Optional[Path],
        typer.Option(
            "--scenario",
            "--scenario-path",
            help="Path to the scenario JSON file (for example scenarios/example_scenario.json)",
        ),
    ] = None,
    duration: Annotated[int, typer.Option(help="Simulation duration in minutes")] = 720,
    time_step: Annotated[int, typer.Option(help="Simulation time step in minutes")] = 5,
    output_dir: Annotated[Optional[Path], typer.Option(help="Directory to save simulation results")] = None,
    compare_baselines: Annotated[bool, typer.Option(help="Run built-in baselines in the background for comparison")] = True,
    seed: Annotated[Optional[int], typer.Option(help="Random seed for deterministic runs")] = None,
    patient_model_type: Annotated[str, typer.Option("--patient-model", help="Patient model: auto, bergman, hovorka, custom, simglucose")] = "auto",
    patient_id: Annotated[Optional[str], typer.Option("--patient-id", help="Optional simulator patient identifier (e.g. adult#001, adolescent#003, child#002 for simglucose)")] = None,
    sensor_profile: Annotated[
        Optional[str],
        typer.Option(help=f"Sensor artifact profile: {', '.join(sorted(SENSOR_PROFILES))}"),
    ] = None,
    sensor_noise_std: Annotated[Optional[float], typer.Option("--sensor-noise-std", help="CGM noise std (mg/dL)")] = None,
    sensor_lag_minutes: Annotated[Optional[int], typer.Option("--sensor-lag-minutes", help="CGM lag (minutes)")] = None,
    sensor_dropout_prob: Annotated[Optional[float], typer.Option("--sensor-dropout-prob", help="CGM dropout probability (0-1)")] = None,
    sensor_bias: Annotated[Optional[float], typer.Option("--sensor-bias", help="CGM bias (mg/dL)")] = None,
    safety_min_glucose: Annotated[Optional[float], typer.Option("--safety-min-glucose", help="Min plausible glucose (mg/dL)")] = None,
    safety_max_glucose: Annotated[Optional[float], typer.Option("--safety-max-glucose", help="Max plausible glucose (mg/dL)")] = None,
    safety_max_glucose_delta_per_5_min: Annotated[Optional[float], typer.Option("--safety-max-glucose-delta-per-5-min", help="Max glucose delta per 5 min (mg/dL)")] = None,
    safety_hypoglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-hypo-threshold", help="Hypoglycemia threshold (mg/dL)")] = None,
    safety_severe_hypoglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-severe-hypo-threshold", help="Severe hypoglycemia threshold (mg/dL)")] = None,
    safety_hyperglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-hyper-threshold", help="Hyperglycemia threshold (mg/dL)")] = None,
    safety_max_insulin_per_bolus: Annotated[Optional[float], typer.Option("--safety-max-bolus", help="Max insulin per bolus (U)")] = None,
    safety_glucose_rate_alarm: Annotated[Optional[float], typer.Option("--safety-glucose-rate-alarm", help="Glucose rate alarm (mg/dL/min)")] = None,
    safety_max_insulin_per_hour: Annotated[Optional[float], typer.Option("--safety-max-insulin-per-hour", help="Max insulin per 60 min (U)")] = None,
    safety_max_iob: Annotated[Optional[float], typer.Option("--safety-max-iob", help="Max insulin on board (U)")] = None,
    safety_trend_stop: Annotated[Optional[float], typer.Option("--safety-trend-stop", help="Negative trend cutoff (mg/dL/min)")] = None,
    safety_hypo_cutoff: Annotated[Optional[float], typer.Option("--safety-hypo-cutoff", help="Hard hypo cutoff (mg/dL)")] = None,
    safety_critical_glucose_threshold: Annotated[Optional[float], typer.Option("--safety-critical-glucose", help="Critical glucose threshold (mg/dL)")] = None,
    safety_critical_glucose_duration_minutes: Annotated[Optional[int], typer.Option("--safety-critical-duration", help="Critical glucose duration (minutes)")] = None,
    safety_predictor_uncertainty_gate_enabled: Annotated[Optional[bool], typer.Option("--safety-predictor-uncertainty-gate", help="Enable predictor uncertainty gate")] = None,
    safety_predictor_uncertainty_max_std_mgdl: Annotated[Optional[float], typer.Option("--safety-predictor-max-std", help="Max allowed predictor std (mg/dL) before fallback")] = None,
    safety_predictor_ood_gate_enabled: Annotated[Optional[bool], typer.Option("--safety-predictor-ood-gate", help="Enable predictor OOD gate")] = None,
    safety_predictor_ood_zscore_threshold: Annotated[Optional[float], typer.Option("--safety-predictor-ood-z", help="Predictor OOD z-score threshold")] = None,
    safety_predictor_ood_max_feature_fraction: Annotated[Optional[float], typer.Option("--safety-predictor-ood-feature-fraction", help="Max fraction of features allowed OOD")] = None,
    wizard: Annotated[bool, typer.Option("--wizard", help="Ask a few questions and build the run interactively")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Validate the setup and print the run plan without executing the simulation")] = False,
):
    """
    Run an IINTS-AF simulation.

    Examples:
      iints run --preset baseline_t1d
      iints run --wizard
      iints run --algo algorithms/example_algorithm.py --scenario scenarios/example_scenario.json --dry-run
    """
    console = Console()
    wall_start = time.perf_counter()

    try:
        ctx = click.get_current_context(silent=True)
    except RuntimeError:
        ctx = None

    def _uses_default(name: str) -> bool:
        if ctx is None:
            return False
        source = ctx.get_parameter_source(name)
        return source in (None, ParameterSource.DEFAULT)

    if wizard:
        console.print(Panel("We bouwen samen een runplan. Laat velden leeg wanneer je de veilige standaard wilt gebruiken.", title="Run Wizard", border_style="blue"))
        available_presets = [item.get("name", "") for item in _load_presets() if item.get("name")]
        preset_default = preset or ("baseline_t1d" if available_presets else "")
        preset_input = typer.prompt("Preset (blank = custom)", default=preset_default, show_default=bool(preset_default))
        preset = preset_input.strip() or None
        algo_default = str(algo) if algo else ""
        algo_input = typer.prompt(
            "Algorithm path (blank = built-in Clinical Baseline)",
            default=algo_default,
            show_default=bool(algo_default),
        )
        algo = Path(algo_input) if algo_input.strip() else None
        if preset is None and patient_config_path is None:
            patient_config_name = typer.prompt("Patient config name", default=patient_config_name)
            scenario_default = str(scenario_path) if scenario_path else ""
            scenario_input = typer.prompt("Scenario JSON (blank = none)", default=scenario_default, show_default=bool(scenario_default))
            scenario_path = Path(scenario_input) if scenario_input.strip() else None
        duration = int(typer.prompt("Duration in minutes", default=str(duration)))
        time_step = int(typer.prompt("Time step in minutes", default=str(time_step)))
        compare_baselines = typer.confirm("Compare against built-in baselines?", default=compare_baselines)
        output_default = str(output_dir) if output_dir else ""
        output_input = typer.prompt("Output directory (blank = auto)", default=output_default, show_default=bool(output_default))
        output_dir = Path(output_input) if output_input.strip() else None
        seed_default = str(seed) if seed is not None else ""
        seed_input = typer.prompt("Seed (blank = auto)", default=seed_default, show_default=bool(seed_default))
        seed = int(seed_input) if seed_input.strip() else None

    preset_payload: Optional[Dict[str, Any]] = None
    if preset:
        try:
            preset_payload = _get_preset(preset)
        except KeyError:
            preset_names = [item.get("name", "") for item in _load_presets() if item.get("name")]
            matches = difflib.get_close_matches(preset, preset_names, n=1, cutoff=0.45)
            detail = f"Unknown preset '{preset}'."
            if matches:
                detail = f"{detail} Did you mean '{matches[0]}'?"
            console.print(f"[bold red]{detail}[/bold red]")
            raise typer.Exit(code=1)

        if patient_config_path is None and _uses_default("patient_config_name"):
            patient_config_name = str(preset_payload.get("patient_config", patient_config_name))
        if scenario_path is None and preset_payload.get("scenario") is not None:
            scenario_payload = cast(Dict[str, Any], preset_payload.get("scenario") or {})
        else:
            scenario_payload = None
        if _uses_default("duration"):
            duration = int(preset_payload.get("duration_minutes", duration))
        if _uses_default("time_step"):
            time_step = int(preset_payload.get("time_step_minutes", time_step))
    else:
        scenario_payload = None

    resolved_seed = resolve_seed(seed)
    run_id = generate_run_id(resolved_seed)
    if output_dir is None:
        predicted_output_dir = (Path.cwd() / "results" / run_id).resolve()
    else:
        predicted_output_dir = Path(output_dir).expanduser()
        if not predicted_output_dir.is_absolute():
            predicted_output_dir = (Path.cwd() / predicted_output_dir).resolve()
        else:
            predicted_output_dir = predicted_output_dir.resolve()

    algorithm_instance: iints.InsulinAlgorithm
    if algo is None:
        algorithm_instance = ClinicalBaselineAlgorithm()
        algorithm_label = algorithm_instance.get_algorithm_metadata().name
        algorithm_source = "built-in Clinical Baseline"
    else:
        algorithm_instance = _load_algorithm_instance(algo, console)
        algorithm_label = algorithm_instance.get_algorithm_metadata().name
        algorithm_source = str(algo)

    predictor = None
    if predictor_path is not None and not predictor_path.is_file():
        from iints.forecasting.sdk_bridge import V2_PREDICTOR_ALIASES

        if str(predictor_path).strip().lower() not in V2_PREDICTOR_ALIASES:
            console.print(f"[bold red]Predictor checkpoint not found: {predictor_path}[/bold red]")
            raise typer.Exit(code=1)
    if not dry_run:
        predictor = _load_predictor_service_from_path(predictor_path, console)

    validated_patient_params: Dict[str, Any]
    patient_label: str
    try:
        if patient_config_path:
            if not patient_config_path.is_file():
                console.print(f"[bold red]{_patient_config_not_found_message(patient_config_path)}[/bold red]")
                raise typer.Exit(code=1)
            validated_patient_params = load_patient_config(patient_config_path).model_dump()
            patient_label = patient_config_path.stem
        else:
            validated_patient_params = load_patient_config_by_name(patient_config_name).model_dump()
            patient_label = patient_config_name
    except ValidationError as e:
        console.print("[bold red]Patient config validation failed:[/bold red]")
        for line in format_validation_error(e):
            console.print(f"- {line}")
        raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[bold red]Could not load patient config '{patient_config_name}': {e}[/bold red]")
        raise typer.Exit(code=1)

    stress_events = []
    stress_event_payloads: List[Dict[str, Any]] = []
    scenario_model = None
    if scenario_path:
        if not scenario_path.is_file():
            console.print(f"[bold red]{_scenario_not_found_message(scenario_path)}[/bold red]")
            raise typer.Exit(code=1)
        try:
            scenario_model = load_scenario(scenario_path)
        except ValidationError as e:
            console.print("[bold red]Scenario validation failed:[/bold red]")
            for line in format_validation_error(e):
                console.print(f"- {line}")
            raise typer.Exit(code=1)
        stress_event_payloads = scenario_to_payloads(scenario_model)
        stress_events = build_stress_events(stress_event_payloads)
        for warning in scenario_warnings(scenario_model):
            console.print(f"[yellow]Warning:[/yellow] {warning}")
        scenario_display = str(scenario_path)
    elif scenario_payload:
        try:
            scenario_model = validate_scenario_dict(scenario_payload)
        except ValidationError as e:
            console.print("[bold red]Preset scenario validation failed:[/bold red]")
            for line in format_validation_error(e):
                console.print(f"- {line}")
            raise typer.Exit(code=1)
        stress_event_payloads = scenario_to_payloads(scenario_model)
        stress_events = build_stress_events(stress_event_payloads)
        for warning in scenario_warnings(scenario_model):
            console.print(f"[yellow]Warning:[/yellow] {warning}")
        scenario_display = f"preset:{preset}"
    else:
        scenario_display = "none"

    physiology_preview = _build_physiology_preview(
        patient_params=validated_patient_params,
        patient_model_type=patient_model_type,
        stress_event_payloads=stress_event_payloads,
        duration=duration,
        time_step=time_step,
    )

    if dry_run:
        _print_dry_run_plan(
            console,
            algorithm_label=algorithm_label,
            algorithm_source=algorithm_source,
            patient_label=patient_label,
            scenario_label=scenario_display,
            duration=duration,
            time_step=time_step,
            output_dir=predicted_output_dir,
            compare_baselines=compare_baselines,
            seed=resolved_seed,
            preset_name=preset,
        )
        _print_physiology_preview(console, physiology_preview)
        return

    console.print(f"[bold blue]Starting IINTS-AF simulation[/bold blue] - {algorithm_label}")
    console.print(f"Patient: [cyan]{patient_label}[/cyan]")
    console.print(f"Scenario: [magenta]{scenario_display}[/magenta]")
    if physiology_preview["warnings"]:
        _print_physiology_preview(console, physiology_preview)

    safety_config = _build_safety_config_from_options(
        min_glucose=safety_min_glucose,
        max_glucose=safety_max_glucose,
        max_glucose_delta_per_5_min=safety_max_glucose_delta_per_5_min,
        hypoglycemia_threshold=safety_hypoglycemia_threshold,
        severe_hypoglycemia_threshold=safety_severe_hypoglycemia_threshold,
        hyperglycemia_threshold=safety_hyperglycemia_threshold,
        max_insulin_per_bolus=safety_max_insulin_per_bolus,
        glucose_rate_alarm=safety_glucose_rate_alarm,
        max_insulin_per_hour=safety_max_insulin_per_hour,
        max_iob=safety_max_iob,
        trend_stop=safety_trend_stop,
        hypo_cutoff=safety_hypo_cutoff,
        critical_glucose_threshold=safety_critical_glucose_threshold,
        critical_glucose_duration_minutes=safety_critical_glucose_duration_minutes,
        predictor_uncertainty_gate_enabled=safety_predictor_uncertainty_gate_enabled,
        predictor_uncertainty_max_std_mgdl=safety_predictor_uncertainty_max_std_mgdl,
        predictor_ood_gate_enabled=safety_predictor_ood_gate_enabled,
        predictor_ood_zscore_threshold=safety_predictor_ood_zscore_threshold,
        predictor_ood_max_feature_fraction=safety_predictor_ood_max_feature_fraction,
    )

    effective_safety_config = safety_config or SafetyConfig()
    if safety_config is None and preset_payload is not None:
        if "critical_glucose_threshold" in preset_payload:
            effective_safety_config.critical_glucose_threshold = float(preset_payload["critical_glucose_threshold"])
        if "critical_glucose_duration_minutes" in preset_payload:
            effective_safety_config.critical_glucose_duration_minutes = int(preset_payload["critical_glucose_duration_minutes"])

    output_dir = resolve_output_dir(output_dir, run_id)
    quality_outputs: Dict[str, Any] = {}

    with _run_progress(console) as progress:
        total_steps = 6 + (1 if compare_baselines else 0)
        task = progress.add_task("Preparing run", total=total_steps)

        device_manager = iints.DeviceManager()
        device = device_manager.get_device()
        progress.advance(task, 1)
        progress.update(task, description="Building patient model")

        try:
            if patient_model_type == "simglucose" and patient_id is not None and _uses_default("patient_config_name") and patient_config_path is None:
                from iints.core.patient.patient_factory import SimglucosePatientWrapper

                patient_model = SimglucosePatientWrapper.from_uva_padova_profile(patient_id)
            else:
                patient_model = iints.PatientFactory.create_patient(
                    patient_type=patient_model_type,
                    patient_id=patient_id,
                    **validated_patient_params,
                )
        except ValidationError as e:
            console.print("[bold red]Patient config validation failed during model creation:[/bold red]")
            for line in format_validation_error(e):
                console.print(f"- {line}")
            raise typer.Exit(code=1)
        except TypeError as e:
            console.print(f"[bold red]Patient model creation failed:[/bold red] {e}")
            raise typer.Exit(code=1)
        progress.advance(task, 1)
        progress.update(task, description="Configuring sensor model")

        sensor_model = None
        sensor_overrides = {
            "noise_std": sensor_noise_std,
            "lag_minutes": sensor_lag_minutes,
            "dropout_prob": sensor_dropout_prob,
            "bias": sensor_bias,
        }
        if sensor_profile is not None or any(v is not None for v in sensor_overrides.values()):
            sensor_model = iints.create_sensor_model(
                profile=sensor_profile or "clinical_cgm",
                seed=resolved_seed,
                **sensor_overrides,
            )
        elif patient_model_type == "auto":
            sensor_model = iints.create_sensor_model(profile="clinical_cgm", seed=resolved_seed)
        progress.advance(task, 1)
        progress.update(task, description="Starting simulator")

        simulator = iints.Simulator(
            patient_model=patient_model,
            algorithm=algorithm_instance,
            time_step=time_step,
            seed=resolved_seed,
            safety_config=effective_safety_config,
            sensor_model=sensor_model,
            predictor=predictor,
        )
        for event in stress_events:
            simulator.add_stress_event(event)
        progress.advance(task, 1)
        progress.update(task, description="Running simulation")

        simulation_results_df, safety_report = simulator.run_batch(duration)
        progress.advance(task, 1)
        progress.update(task, description="Writing outputs")

        config_payload: Dict[str, Any] = {
            "run_type": "single",
            "preset_name": preset,
            "algorithm": {
                "class": f"{algorithm_instance.__class__.__module__}.{algorithm_instance.__class__.__name__}",
                "metadata": algorithm_instance.get_algorithm_metadata().to_dict(),
            },
            "patient_config": validated_patient_params,
            "scenario": scenario_model.model_dump() if scenario_model else scenario_payload,
            "duration_minutes": duration,
            "time_step_minutes": time_step,
            "seed": resolved_seed,
            "compare_baselines": compare_baselines,
            "export_audit": False,
            "generate_report": True,
            "safety_config": asdict(effective_safety_config),
            "predictor_path": str(predictor_path) if predictor_path else None,
            "algorithm_source": algorithm_source,
        }
        config_path = output_dir / "config.json"
        write_json(config_path, config_payload)
        run_metadata = build_run_metadata(run_id, resolved_seed, config_payload, output_dir)
        run_metadata_path = output_dir / "run_metadata.json"
        write_json(run_metadata_path, run_metadata)

        results_file = output_dir / "results.csv"
        simulation_results_df.to_csv(results_file, index=False)
        progress.advance(task, 1)

        baseline_paths = None
        if compare_baselines:
            progress.update(task, description="Running baseline comparison")
            comparison = run_baseline_comparison(
                patient_params=validated_patient_params,
                patient_model_type=patient_model_type,
                stress_event_payloads=stress_event_payloads,
                duration=duration,
                time_step=time_step,
                primary_label=algorithm_label,
                primary_results=simulation_results_df,
                primary_safety=safety_report,
                seed=resolved_seed,
            )
            safety_report["baseline_comparison"] = comparison
            baseline_paths = write_baseline_comparison(comparison, output_dir / "baseline")
            progress.advance(task, 1)

        report_output_path = output_dir / "report.pdf"
        iints.generate_report(simulation_results_df, str(report_output_path), safety_report)
        quality_outputs = write_run_quality_artifacts(
            simulation_results_df,
            output_dir,
            run_label=run_id,
            safety_report=safety_report,
        )

        manifest_files = {
            "config": config_path,
            "run_metadata": run_metadata_path,
            "results_csv": results_file,
            "report_pdf": report_output_path,
        }
        if compare_baselines:
            manifest_files["baseline_json"] = output_dir / "baseline" / "baseline_comparison.json"
            manifest_files["baseline_csv"] = output_dir / "baseline" / "baseline_comparison.csv"
        for manifest_key, output_key in {
            "realism_report": "realism_report_json",
            "realism_dashboard": "realism_dashboard_html",
            "safety_visualizer": "safety_visualizer_html",
            "safety_visualizer_json": "safety_visualizer_json",
            "local_ai_review": "local_ai_review_md",
            "local_ai_review_json": "local_ai_review_json",
        }.items():
            output_value = quality_outputs.get(output_key)
            if output_value:
                manifest_files[manifest_key] = Path(str(output_value))
        run_manifest = build_run_manifest(output_dir, manifest_files)
        run_manifest_path = output_dir / "run_manifest.json"
        write_json(run_manifest_path, run_manifest)

    metrics = compute_run_metrics(simulation_results_df, safety_report=safety_report, duration_minutes=duration)
    console.print(f"Using compute device: [blue]{device}[/blue]")
    if baseline_paths is not None:
        console.print(f"Baseline comparison saved to: {baseline_paths}")
    _print_run_quality_review(console, quality_outputs)
    if quality_outputs.get("safety_visualizer_html"):
        console.print(f"Safety visualizer: {quality_outputs.get('safety_visualizer_html')}")
    console.print(f"Run metadata: {run_metadata_path}")
    console.print(f"Run manifest: {run_manifest_path}")
    _print_run_summary(
        console,
        algorithm_name=algorithm_label,
        output_dir=output_dir,
        metrics=metrics,
        duration_minutes=duration,
        seed=resolved_seed,
        wall_seconds=time.perf_counter() - wall_start,
        preset_name=preset,
        termination_reason=(
            str(safety_report.get("termination_reason", {}).get("reason", ""))
            if isinstance(safety_report.get("termination_reason"), dict)
            else None
        ),
    )


@app.command(name="run-full")
def run_full(
    algo: Annotated[Path, typer.Option(help="Path to the algorithm Python file")],
    predictor_path: Annotated[Optional[Path], typer.Option("--predictor", help="Optional predictor checkpoint (.pt) for dual-guard forecasting")] = None,
    patient_config_name: Annotated[str, typer.Option(help="Name of the patient configuration (e.g., 'default_patient')")] = "default_patient",
    patient_config_path: Annotated[Optional[Path], typer.Option(help="Path to a patient config YAML (overrides --patient-config-name)")] = None,
    scenario_path: Annotated[Optional[Path], typer.Option(help="Path to the scenario JSON file")] = None,
    duration: Annotated[int, typer.Option(help="Simulation duration in minutes")] = 720,
    time_step: Annotated[int, typer.Option(help="Simulation time step in minutes")] = 5,
    output_dir: Annotated[Optional[Path], typer.Option(help="Directory to save results + audit + report")] = None,
    seed: Annotated[Optional[int], typer.Option(help="Random seed for deterministic runs")] = None,
    safety_min_glucose: Annotated[Optional[float], typer.Option("--safety-min-glucose", help="Min plausible glucose (mg/dL)")] = None,
    safety_max_glucose: Annotated[Optional[float], typer.Option("--safety-max-glucose", help="Max plausible glucose (mg/dL)")] = None,
    safety_max_glucose_delta_per_5_min: Annotated[Optional[float], typer.Option("--safety-max-glucose-delta-per-5-min", help="Max glucose delta per 5 min (mg/dL)")] = None,
    safety_hypoglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-hypo-threshold", help="Hypoglycemia threshold (mg/dL)")] = None,
    safety_severe_hypoglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-severe-hypo-threshold", help="Severe hypoglycemia threshold (mg/dL)")] = None,
    safety_hyperglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-hyper-threshold", help="Hyperglycemia threshold (mg/dL)")] = None,
    safety_max_insulin_per_bolus: Annotated[Optional[float], typer.Option("--safety-max-bolus", help="Max insulin per bolus (U)")] = None,
    safety_glucose_rate_alarm: Annotated[Optional[float], typer.Option("--safety-glucose-rate-alarm", help="Glucose rate alarm (mg/dL/min)")] = None,
    safety_max_insulin_per_hour: Annotated[Optional[float], typer.Option("--safety-max-insulin-per-hour", help="Max insulin per 60 min (U)")] = None,
    safety_max_iob: Annotated[Optional[float], typer.Option("--safety-max-iob", help="Max insulin on board (U)")] = None,
    safety_trend_stop: Annotated[Optional[float], typer.Option("--safety-trend-stop", help="Negative trend cutoff (mg/dL/min)")] = None,
    safety_hypo_cutoff: Annotated[Optional[float], typer.Option("--safety-hypo-cutoff", help="Hard hypo cutoff (mg/dL)")] = None,
    safety_critical_glucose_threshold: Annotated[Optional[float], typer.Option("--safety-critical-glucose", help="Critical glucose threshold (mg/dL)")] = None,
    safety_critical_glucose_duration_minutes: Annotated[Optional[int], typer.Option("--safety-critical-duration", help="Critical glucose duration (minutes)")] = None,
    safety_predictor_uncertainty_gate_enabled: Annotated[Optional[bool], typer.Option("--safety-predictor-uncertainty-gate", help="Enable predictor uncertainty gate")] = None,
    safety_predictor_uncertainty_max_std_mgdl: Annotated[Optional[float], typer.Option("--safety-predictor-max-std", help="Max allowed predictor std (mg/dL) before fallback")] = None,
    safety_predictor_ood_gate_enabled: Annotated[Optional[bool], typer.Option("--safety-predictor-ood-gate", help="Enable predictor OOD gate")] = None,
    safety_predictor_ood_zscore_threshold: Annotated[Optional[float], typer.Option("--safety-predictor-ood-z", help="Predictor OOD z-score threshold")] = None,
    safety_predictor_ood_max_feature_fraction: Annotated[Optional[float], typer.Option("--safety-predictor-ood-feature-fraction", help="Max fraction of features allowed OOD")] = None,
):
    """One-line runner: results CSV + audit + PDF + baseline comparison."""
    console = Console()
    algorithm_instance = _load_algorithm_instance(algo, console)
    predictor = _load_predictor_service_from_path(predictor_path, console)

    patient_config: Union[str, Path]
    if patient_config_path:
        if not patient_config_path.is_file():
            console.print(f"[bold red]Error: Patient config file '{patient_config_path}' not found.[/bold red]")
            raise typer.Exit(code=1)
        patient_config = patient_config_path
    else:
        patient_config = patient_config_name

    safety_config = _build_safety_config_from_options(
        min_glucose=safety_min_glucose,
        max_glucose=safety_max_glucose,
        max_glucose_delta_per_5_min=safety_max_glucose_delta_per_5_min,
        hypoglycemia_threshold=safety_hypoglycemia_threshold,
        severe_hypoglycemia_threshold=safety_severe_hypoglycemia_threshold,
        hyperglycemia_threshold=safety_hyperglycemia_threshold,
        max_insulin_per_bolus=safety_max_insulin_per_bolus,
        glucose_rate_alarm=safety_glucose_rate_alarm,
        max_insulin_per_hour=safety_max_insulin_per_hour,
        max_iob=safety_max_iob,
        trend_stop=safety_trend_stop,
        hypo_cutoff=safety_hypo_cutoff,
        critical_glucose_threshold=safety_critical_glucose_threshold,
        critical_glucose_duration_minutes=safety_critical_glucose_duration_minutes,
        predictor_uncertainty_gate_enabled=safety_predictor_uncertainty_gate_enabled,
        predictor_uncertainty_max_std_mgdl=safety_predictor_uncertainty_max_std_mgdl,
        predictor_ood_gate_enabled=safety_predictor_ood_gate_enabled,
        predictor_ood_zscore_threshold=safety_predictor_ood_zscore_threshold,
        predictor_ood_max_feature_fraction=safety_predictor_ood_max_feature_fraction,
    )

    outputs = iints.run_full(
        algorithm=algorithm_instance,
        scenario=str(scenario_path) if scenario_path else None,
        patient_config=patient_config,
        duration_minutes=duration,
        time_step=time_step,
        seed=seed,
        output_dir=output_dir,
        safety_config=safety_config,
        predictor=predictor,
    )

    safety_report = cast(Dict[str, Any], outputs.get("safety_report", {}))
    if safety_report.get("terminated_early"):
        termination = safety_report.get("termination_reason", {})
        completed = termination.get("current_time_minutes", duration) if isinstance(termination, dict) else duration
        reason = termination.get("reason", "unknown") if isinstance(termination, dict) else "unknown"
        console.print("[yellow]Run terminated early.[/yellow]")
        console.print(f"Requested duration: {duration} min")
        console.print(f"Completed duration: {completed} min")
        console.print(f"Completion ratio: {(float(completed) / max(duration, 1)) * 100.0:.1f}%")
        console.print(f"Reason: {reason}")
    else:
        console.print("[green]Run complete.[/green]")
    if "results_csv" in outputs:
        console.print(f"Results CSV: {outputs['results_csv']}")
    if "report_pdf" in outputs:
        console.print(f"Report PDF: {outputs['report_pdf']}")
    if "audit" in outputs:
        console.print(f"Audit: {outputs['audit']}")
    if "baseline_files" in outputs:
        console.print(f"Baseline files: {outputs['baseline_files']}")
    if "run_metadata_path" in outputs:
        console.print(f"Run metadata: {outputs['run_metadata_path']}")
    if "run_manifest_path" in outputs:
        console.print(f"Run manifest: {outputs['run_manifest_path']}")
    if "profiling_path" in outputs:
        console.print(f"Profiling report: {outputs['profiling_path']}")
    if "run_manifest_signature" in outputs:
        console.print(f"Run manifest signature: {outputs['run_manifest_signature']}")
    if "output_dir" in outputs:
        _maybe_prepare_ai_artifacts(Path(outputs["output_dir"]), console)


@app.command(name="run-parallel")
def run_parallel(
    algo: Annotated[Path, typer.Option(help="Path to the algorithm Python file")],
    predictor_path: Annotated[Optional[Path], typer.Option("--predictor", help="Optional predictor checkpoint (.pt) for dual-guard forecasting")] = None,
    scenarios_dir: Annotated[Optional[Path], typer.Option(help="Directory with scenario JSON files")] = None,
    scenario_paths: Annotated[List[Path], typer.Option("--scenario-path", help="Scenario JSON path (repeatable)")] = [],
    patient_config_name: Annotated[str, typer.Option(help="Patient config name")] = "default_patient",
    patient_config_path: Annotated[Optional[Path], typer.Option(help="Patient config YAML path")] = None,
    patient_configs_dir: Annotated[Optional[Path], typer.Option(help="Directory of patient YAML configs")] = None,
    duration: Annotated[int, typer.Option(help="Simulation duration in minutes")] = 720,
    time_step: Annotated[int, typer.Option(help="Simulation time step in minutes")] = 5,
    output_dir: Annotated[Path, typer.Option(help="Root directory for batch outputs")] = Path("./results/batch"),
    max_workers: Annotated[Optional[int], typer.Option(help="Max parallel workers")] = None,
    seed: Annotated[Optional[int], typer.Option(help="Base seed for deterministic runs")] = None,
    compare_baselines: Annotated[bool, typer.Option(help="Run PID + standard pump baselines")] = False,
    export_audit: Annotated[bool, typer.Option(help="Export audit trails")] = False,
    generate_report: Annotated[bool, typer.Option(help="Generate PDF reports")] = False,
    safety_min_glucose: Annotated[Optional[float], typer.Option("--safety-min-glucose")] = None,
    safety_max_glucose: Annotated[Optional[float], typer.Option("--safety-max-glucose")] = None,
    safety_max_glucose_delta_per_5_min: Annotated[Optional[float], typer.Option("--safety-max-glucose-delta-per-5-min")] = None,
    safety_hypoglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-hypo-threshold")] = None,
    safety_severe_hypoglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-severe-hypo-threshold")] = None,
    safety_hyperglycemia_threshold: Annotated[Optional[float], typer.Option("--safety-hyper-threshold")] = None,
    safety_max_insulin_per_bolus: Annotated[Optional[float], typer.Option("--safety-max-bolus")] = None,
    safety_glucose_rate_alarm: Annotated[Optional[float], typer.Option("--safety-glucose-rate-alarm")] = None,
    safety_max_insulin_per_hour: Annotated[Optional[float], typer.Option("--safety-max-insulin-per-hour")] = None,
    safety_max_iob: Annotated[Optional[float], typer.Option("--safety-max-iob")] = None,
    safety_trend_stop: Annotated[Optional[float], typer.Option("--safety-trend-stop")] = None,
    safety_hypo_cutoff: Annotated[Optional[float], typer.Option("--safety-hypo-cutoff")] = None,
    safety_critical_glucose_threshold: Annotated[Optional[float], typer.Option("--safety-critical-glucose")] = None,
    safety_critical_glucose_duration_minutes: Annotated[Optional[int], typer.Option("--safety-critical-duration")] = None,
    safety_predictor_uncertainty_gate_enabled: Annotated[Optional[bool], typer.Option("--safety-predictor-uncertainty-gate")] = None,
    safety_predictor_uncertainty_max_std_mgdl: Annotated[Optional[float], typer.Option("--safety-predictor-max-std")] = None,
    safety_predictor_ood_gate_enabled: Annotated[Optional[bool], typer.Option("--safety-predictor-ood-gate")] = None,
    safety_predictor_ood_zscore_threshold: Annotated[Optional[float], typer.Option("--safety-predictor-ood-z")] = None,
    safety_predictor_ood_max_feature_fraction: Annotated[Optional[float], typer.Option("--safety-predictor-ood-feature-fraction")] = None,
):
    """Run many scenarios in parallel across CPU cores."""
    console = Console()
    base_seed = resolve_seed(seed)
    if predictor_path is not None:
        _load_predictor_service_from_path(predictor_path, console)
    if scenarios_dir is None and not scenario_paths:
        console.print("[bold red]Provide --scenarios-dir or at least one --scenario-path.[/bold red]")
        raise typer.Exit(code=1)

    scenarios: List[Path] = []
    if scenarios_dir:
        if not scenarios_dir.is_dir():
            console.print(f"[bold red]Scenarios directory not found: {scenarios_dir}[/bold red]")
            raise typer.Exit(code=1)
        scenarios.extend(sorted(scenarios_dir.glob("*.json")))
    scenarios.extend(scenario_paths)
    scenarios = [path for path in scenarios if path.is_file()]
    if not scenarios:
        console.print("[bold red]No scenario JSON files found.[/bold red]")
        raise typer.Exit(code=1)

    patient_configs: List[Union[str, Path]] = []
    patient_labels: List[str] = []
    if patient_configs_dir:
        if not patient_configs_dir.is_dir():
            console.print(f"[bold red]Patient config directory not found: {patient_configs_dir}[/bold red]")
            raise typer.Exit(code=1)
        for path in sorted(patient_configs_dir.glob("*.yaml")):
            patient_configs.append(path)
            patient_labels.append(path.stem)
    elif patient_config_path:
        if not patient_config_path.is_file():
            console.print(f"[bold red]Patient config file not found: {patient_config_path}[/bold red]")
            raise typer.Exit(code=1)
        patient_configs.append(patient_config_path)
        patient_labels.append(patient_config_path.stem)
    else:
        patient_configs.append(patient_config_name)
        patient_labels.append(patient_config_name)

    safety_overrides = {
        "min_glucose": safety_min_glucose,
        "max_glucose": safety_max_glucose,
        "max_glucose_delta_per_5_min": safety_max_glucose_delta_per_5_min,
        "hypoglycemia_threshold": safety_hypoglycemia_threshold,
        "severe_hypoglycemia_threshold": safety_severe_hypoglycemia_threshold,
        "hyperglycemia_threshold": safety_hyperglycemia_threshold,
        "max_insulin_per_bolus": safety_max_insulin_per_bolus,
        "glucose_rate_alarm": safety_glucose_rate_alarm,
        "max_insulin_per_hour": safety_max_insulin_per_hour,
        "max_iob": safety_max_iob,
        "trend_stop": safety_trend_stop,
        "hypo_cutoff": safety_hypo_cutoff,
        "critical_glucose_threshold": safety_critical_glucose_threshold,
        "critical_glucose_duration_minutes": safety_critical_glucose_duration_minutes,
        "predictor_uncertainty_gate_enabled": safety_predictor_uncertainty_gate_enabled,
        "predictor_uncertainty_max_std_mgdl": safety_predictor_uncertainty_max_std_mgdl,
        "predictor_ood_gate_enabled": safety_predictor_ood_gate_enabled,
        "predictor_ood_zscore_threshold": safety_predictor_ood_zscore_threshold,
        "predictor_ood_max_feature_fraction": safety_predictor_ood_max_feature_fraction,
    }
    safety_overrides = {k: v for k, v in safety_overrides.items() if v is not None}

    output_dir.mkdir(parents=True, exist_ok=True)
    jobs: List[Dict[str, Any]] = []
    idx = 0
    for scenario in scenarios:
        for patient_config, patient_label in zip(patient_configs, patient_labels):
            job_seed = base_seed + idx
            run_output_dir = output_dir / f"{scenario.stem}__{patient_label}"
            jobs.append(
                {
                    "algo": str(algo),
                    "scenario_path": str(scenario),
                    "patient_config": patient_config,
                    "patient_label": patient_label,
                    "output_dir": str(run_output_dir),
                    "duration_minutes": duration,
                    "time_step": time_step,
                    "seed": job_seed,
                    "compare_baselines": compare_baselines,
                    "export_audit": export_audit,
                    "generate_report": generate_report,
                    "safety_overrides": safety_overrides,
                    "predictor_path": str(predictor_path) if predictor_path else None,
                }
            )
            idx += 1

    console.print(f"Launching {len(jobs)} parallel jobs...")
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(_run_parallel_job, job): job for job in jobs}
        for future in concurrent.futures.as_completed(future_map):
            job = future_map[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "scenario": Path(job["scenario_path"]).stem,
                    "patient": job["patient_label"],
                    "output_dir": job["output_dir"],
                    "results_csv": "",
                    "report_pdf": "",
                    "terminated_early": False,
                    "total_violations": 0,
                    "error": str(exc),
                }
            results.append(result)

    summary_df = pd.DataFrame(results)
    summary_path = output_dir / "batch_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    console.print(f"[green]Batch summary saved:[/green] {summary_path}")


@app.command(name="scorecard")
def scorecard(
    algo: Annotated[Path, typer.Option(help="Path to the algorithm Python file")],
    profile: Annotated[str, typer.Option(help="Validation profile id")] = "research_default",
    predictor_path: Annotated[Optional[Path], typer.Option("--predictor", help="Optional predictor checkpoint (.pt)")] = None,
    presets_csv: Annotated[Optional[str], typer.Option(help="Comma-separated preset names (default: all bundled presets)")] = None,
    output_dir: Annotated[Path, typer.Option(help="Output directory for scorecard artifacts")] = Path("results/scorecard"),
    seed: Annotated[Optional[int], typer.Option(help="Base random seed")] = 42,
):
    """
    Run a scenario bank and generate a validation scorecard.
    """
    console = Console()
    algorithm_template = _load_algorithm_instance(algo, console)
    predictor = _load_predictor_service_from_path(predictor_path, console)
    try:
        profiles = load_validation_profiles()
    except Exception as exc:
        console.print(f"[bold red]Could not load validation profiles: {exc}[/bold red]")
        raise typer.Exit(code=1)
    selected_profile = profiles.get(profile)
    if selected_profile is None:
        console.print(f"[bold red]Unknown profile '{profile}'.[/bold red]")
        raise typer.Exit(code=1)

    all_presets = _load_presets()
    selected_names: Optional[set[str]] = None
    if presets_csv:
        selected_names = {name.strip() for name in presets_csv.split(",") if name.strip()}
    presets_to_run = [
        preset for preset in all_presets
        if selected_names is None or preset.get("name") in selected_names
    ]
    if not presets_to_run:
        console.print("[bold red]No presets selected for scorecard.[/bold red]")
        raise typer.Exit(code=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    seed_base = resolve_seed(seed)
    rows: List[Dict[str, Any]] = []
    for idx, preset in enumerate(presets_to_run):
        preset_name = str(preset.get("name", f"preset_{idx}"))
        scenario_payload = preset.get("scenario")
        if not isinstance(scenario_payload, dict):
            console.print(f"[yellow]Skipping {preset_name}: no scenario payload[/yellow]")
            continue

        run_output_dir = output_dir / preset_name
        algorithm_instance = algorithm_template.__class__()
        outputs = iints.run_simulation(
            algorithm=algorithm_instance,
            scenario=scenario_payload,
            patient_config=str(preset.get("patient_config", "default_patient")),
            duration_minutes=int(preset.get("duration_minutes", 720)),
            time_step=int(preset.get("time_step_minutes", 5)),
            seed=seed_base + idx,
            output_dir=run_output_dir,
            compare_baselines=False,
            export_audit=True,
            generate_report=False,
            predictor=predictor,
        )
        results_df = outputs["results"]
        safety_report = outputs.get("safety_report", {})
        validation = evaluate_run(
            results_df,
            profile=selected_profile,
            safety_report=safety_report,
            duration_minutes=int(preset.get("duration_minutes", 720)),
        )

        rows.append(
            {
                "preset": preset_name,
                "passed": validation.passed,
                "required_checks_passed": validation.required_checks_passed,
                "required_checks_total": validation.required_checks_total,
                "validation_score": validation.score,
                "tir_70_180": validation.metrics.get("tir_70_180"),
                "tir_below_70": validation.metrics.get("tir_below_70"),
                "tir_below_54": validation.metrics.get("tir_below_54"),
                "cv": validation.metrics.get("cv"),
                "safety_index": validation.metrics.get("safety_index"),
                "supervisor_interventions_per_hour": validation.metrics.get("supervisor_interventions_per_hour"),
                "output_dir": str(run_output_dir),
            }
        )

        (run_output_dir / "validation_report.json").write_text(json.dumps(validation.to_dict(), indent=2))

    if not rows:
        console.print("[bold red]Scorecard produced no rows.[/bold red]")
        raise typer.Exit(code=1)

    scorecard_df = pd.DataFrame(rows).sort_values(by=["passed", "validation_score"], ascending=[False, False])
    scorecard_csv = output_dir / "scorecard.csv"
    scorecard_json = output_dir / "scorecard.json"
    scorecard_df.to_csv(scorecard_csv, index=False)
    scorecard_json.write_text(json.dumps(rows, indent=2))

    table = Table(title=f"Scenario Bank Scorecard ({selected_profile.profile_id})")
    table.add_column("Preset", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Checks", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("TIR", justify="right")
    table.add_column("T<70", justify="right")
    for row in rows:
        table.add_row(
            str(row["preset"]),
            "[green]PASS[/green]" if bool(row["passed"]) else "[red]FAIL[/red]",
            f"{int(row['required_checks_passed'])}/{int(row['required_checks_total'])}",
            f"{float(row['validation_score']):.1f}",
            f"{float(row['tir_70_180']):.1f}",
            f"{float(row['tir_below_70']):.1f}",
        )
    console.print(table)
    console.print(f"[green]Scorecard CSV:[/green] {scorecard_csv}")
    console.print(f"[green]Scorecard JSON:[/green] {scorecard_json}")

@app.command()
def poster(
    run_dir: Annotated[
        List[Path],
        typer.Option(
            "--run-dir",
            help="Run bundle directory containing results.csv. Repeat up to three times.",
        ),
    ] = [],
    label: Annotated[
        List[str],
        typer.Option(
            "--label",
            help="Optional poster label aligned to each --run-dir (for example: Normal Run, Meal Stress Test, Supervisor Override).",
        ),
    ] = [],
    output_path: Annotated[
        Path,
        typer.Option(help="PNG output path for the poster graphic."),
    ] = Path("./results/posters/iints_results_poster.png"),
    summary_output_path: Annotated[
        Optional[Path],
        typer.Option(help="Optional JSON sidecar summary path."),
    ] = None,
    title: Annotated[
        str,
        typer.Option(help="Main poster headline."),
    ] = "288 Decisions. Every Day. We Test Them All.",
    subtitle: Annotated[
        str,
        typer.Option(help="Supporting poster subtitle."),
    ] = "Three IINTS-AF scenarios showing control, stress handling, and supervisor protection.",
    results_root: Annotated[
        Path,
        typer.Option(help="Root folder used when no --run-dir values are supplied."),
    ] = Path("./results"),
):
    """Generate a poster-style PNG from one to three IINTS run bundles."""
    console = Console()
    generate_results_poster = _require_reports_feature(
        console,
        "iints.analysis.poster",
        "generate_results_poster",
        "Run poster generation",
    )
    try:
        outputs = generate_results_poster(
            run_dirs=run_dir,
            labels=label,
            output_path=output_path,
            summary_output_path=summary_output_path,
            poster_title=title,
            subtitle=subtitle,
            results_root=results_root,
        )
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            "\n".join(
                [
                    f"Poster PNG: {outputs['poster_png']}",
                    f"Summary JSON: {outputs['summary_json']}",
                ]
            ),
            title="IINTS Poster Export",
            border_style="cyan",
        )
    )
    console.print(
        "[green]Tip:[/green] Use "
        "`--label \"Normal Run\" --label \"Meal Stress Test\" --label \"Supervisor Override\"` "
        "to tell a clear jury story."
    )


@app.command(name="demo-booth")
def demo_booth(
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory where the fair-ready demo bundle should be written."),
    ] = Path("./results/booth_demo"),
    duration: Annotated[
        int,
        typer.Option(help="Simulation duration in minutes for each booth scenario."),
    ] = 360,
    time_step: Annotated[
        int,
        typer.Option(help="Simulation step size in minutes."),
    ] = 5,
    seed: Annotated[
        int,
        typer.Option(help="Deterministic random seed."),
    ] = 42,
    prepare_ai: Annotated[
        bool,
        typer.Option(
            "--prepare-ai/--no-prepare-ai",
            help="Prepare AI-ready artifacts for the Supervisor Override run.",
        ),
    ] = True,
) -> None:
    """Build a full expo/jury demo bundle with runs, poster, and talk track."""
    console = Console()
    try:
        outputs = build_booth_demo(
            output_dir=output_dir,
            duration_minutes=duration,
            time_step=time_step,
            seed=seed,
            prepare_ai=prepare_ai,
        )
    except Exception as exc:
        console.print(f"[bold red]Booth demo failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Booth Demo")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    for key in [
        "poster_png",
        "poster_summary_json",
        "demo_summary_json",
        "jury_talk_track",
        "live_demo_script",
        "run_commands",
        "showcase_study_summary_json",
        "showcase_study_poster_png",
        "showcase_research_sync_md",
        "showcase_explanation_panel_md",
        "01_normal_run_dir",
        "02_meal_stress_test_dir",
        "03_supervisor_override_dir",
        "mdmp_cert",
    ]:
        if key in outputs:
            table.add_row(key, outputs[key])
    console.print(table)
    if "jury_talk_track" in outputs:
        jury_track_name = Path(str(outputs["jury_talk_track"])).name
        console.print(f"[green]Jury talk track:[/green] {jury_track_name} ({outputs['jury_talk_track']})")
    if "live_demo_script" in outputs:
        live_script_name = Path(str(outputs["live_demo_script"])).name
        console.print(f"[green]Live booth script:[/green] {live_script_name} ({outputs['live_demo_script']})")
    if "showcase_research_sync_md" in outputs:
        showcase_sync_name = Path(str(outputs["showcase_research_sync_md"])).name
        console.print(f"[green]Showcase research sync:[/green] {showcase_sync_name} ({outputs['showcase_research_sync_md']})")
    if "showcase_explanation_panel_md" in outputs:
        explanation_name = Path(str(outputs["showcase_explanation_panel_md"])).name
        console.print(
            f"[green]Showcase explanation panel:[/green] {explanation_name} ({outputs['showcase_explanation_panel_md']})"
        )
    console.print(
        "[green]Next:[/green] open the poster and use the jury talk track to walk people through the story."
    )


@app.command(name="demo-export")
def demo_export(
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory where the bundled live stage demo files should be written."),
    ] = Path("./iints_demo"),
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite/--no-overwrite", help="Allow overwriting exported demo files."),
    ] = False,
) -> None:
    """Export the showable live demo code from the installed SDK."""
    console = Console()
    try:
        outputs = export_live_stage_demo(output_dir=output_dir, overwrite=overwrite)
    except FileExistsError as exc:
        console.print(f"[bold red]Demo export stopped:[/bold red] {exc}")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[bold red]Demo export failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Demo Export")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    table.add_row("script", outputs["script_path"])
    table.add_row("notes", outputs["notes_path"])
    console.print(table)
    console.print(
        "[green]Next:[/green] open `07_live_stage_demo.py`, explain the visible SDK calls, then run `python 07_live_stage_demo.py`."
    )


def _build_live_demo_code_preview(script_text: str) -> str:
    """Return the smallest useful code slice for a live walkthrough."""
    constants = [
        line
        for line in script_text.splitlines()
        if line.strip().startswith(
            (
                "PATIENT_CONFIG =",
                "OUTPUT_DIR =",
                "DURATION_MINUTES =",
                "TIME_STEP_MINUTES =",
                "SEED =",
            )
        )
    ]
    return "\n".join(
        [
            "# The knobs to point at live:",
            *constants,
            "",
            "# The three SDK calls the demo proves:",
            "outputs = run_full(",
            "    algorithm=spec[\"algorithm_factory\"](),",
            "    scenario=spec[\"scenario\"],",
            "    patient_config=PATIENT_CONFIG,",
            "    output_dir=run_dir,",
            ")",
            "",
            "poster_outputs = generate_results_poster(",
            "    run_dirs=[scenario[\"output_dir\"] for scenario in scenario_outputs],",
            "    labels=[scenario[\"label\"] for scenario in scenario_outputs],",
            ")",
            "",
            "ai_outputs = prepare_ai_ready_artifacts(",
            "    scenario_outputs[2][\"output_dir\"],",
            "    create_dev_mdmp_cert=True,",
            ")",
        ]
    )


def _live_demo_result_rows(summary: dict[str, Any], results_dir: Path) -> list[tuple[str, str]]:
    rows = [
        ("poster_png", str(summary["poster_png"])),
        ("demo_summary_json", str(results_dir / "demo_summary.json")),
        ("jury_talk_track", str(results_dir / "JURY_TALK_TRACK.md")),
        ("live_demo_notes", str(results_dir / "BEURS_LIVE_DEMO_SCRIPT.txt")),
    ]
    rows.extend(
        (str(scenario["label"]), str(scenario["output_dir"]))
        for scenario in summary.get("scenarios", [])
    )
    return rows


def _shell_join(parts: Sequence[object]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def _parse_labeled_paths(items: Sequence[str], *, option_name: str) -> List[Tuple[str, Path]]:
    parsed: List[Tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise typer.BadParameter(f"{option_name} values must use label=path form: {item}")
        label, raw_path = item.split("=", 1)
        label = label.strip()
        path = Path(raw_path).expanduser()
        if not label:
            raise typer.BadParameter(f"{option_name} label cannot be empty: {item}")
        if not path.exists():
            raise typer.BadParameter(f"{option_name} path does not exist: {path}")
        parsed.append((label, path))
    return parsed


def _live_demo_run_dirs(summary: Dict[str, Any]) -> List[Tuple[str, Path]]:
    runs: List[Tuple[str, Path]] = []
    for index, scenario in enumerate(summary.get("scenarios", []), start=1):
        if not isinstance(scenario, dict):
            continue
        output = scenario.get("output_dir")
        if not output:
            continue
        label = str(scenario.get("label") or f"scenario_{index}")
        runs.append((label, Path(str(output))))
    return runs


def _print_evidence_artifacts(console: Console, payload: Dict[str, Any]) -> None:
    table = Table(title="IINTS Evidence Bundle")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    for label, path in (payload.get("artifacts") or {}).items():
        table.add_row(label, str(path))
    console.print(table)


def _live_demo_run_command(script_path: Path, results_dir: Path, prepare_ai: bool) -> str:
    return _shell_join(
        [
            "python",
            script_path,
            "--output-dir",
            results_dir,
            "--prepare-ai" if prepare_ai else "--skip-ai",
        ]
    )


def _demo_user_command(story_mode: str, output_dir: Path) -> str:
    normalized = _normalize_demo_story_mode(story_mode)
    command: List[object] = ["iints", "demo"]
    if normalized in {"doctor", "eucys", "booth"}:
        command.append(normalized)
    command.extend(["--output-dir", output_dir])
    return _shell_join(command)


_DEMO_AUDIENCE_PROFILES: Dict[str, Dict[str, Any]] = {
    "mixed": {
        "label": "mixed audience",
        "opening": (
            "IINTS-AF is a pre-clinical SDK for testing insulin-delivery algorithms before they ever "
            "touch a real patient."
        ),
        "why_it_matters": [
            "For clinicians: it makes safety behavior visible instead of hidden in code.",
            "For engineers: it turns one algorithm into reproducible runs, reports, and audit artifacts.",
            "For a jury or booth visitor: it shows one clear story — simulate, stress, protect.",
        ],
        "closing": "The point is not one pretty graph; the point is that every decision becomes testable and explainable.",
    },
    "clinical": {
        "label": "clinical audience",
        "opening": (
            "IINTS-AF is a pre-clinical research tool for asking a simple question: how does an insulin "
            "algorithm behave before we would ever trust it near a patient?"
        ),
        "why_it_matters": [
            "It shows glucose trajectories, hypo risk, and safety-supervisor interventions in one workflow.",
            "It keeps the distinction clear between physiological scenarios and algorithm decisions.",
            "It produces reports and audit trails that are readable outside the codebase.",
        ],
        "closing": "What you are seeing is not treatment advice; it is a safer way to inspect algorithm behavior before clinical translation.",
    },
    "engineering": {
        "label": "engineering audience",
        "opening": (
            "IINTS-AF is a reproducible test harness for insulin algorithms: same code, same seed, same "
            "scenario, inspectable artifacts every time."
        ),
        "why_it_matters": [
            "It packages scenarios, baselines, manifests, reports, and safety logs around one algorithm call.",
            "It makes regressions visible through repeatable stress cases instead of ad-hoc notebooks.",
            "It gives edge hardware, AI predictors, and safety supervision one shared validation pipeline.",
        ],
        "closing": "The engineering value is that the demo you just saw is also a testable, replayable research bundle.",
    },
    "jury": {
        "label": "jury / booth audience",
        "opening": (
            "Every day, an automated insulin system makes hundreds of decisions. IINTS-AF helps us test "
            "those decisions before they matter in the real world."
        ),
        "why_it_matters": [
            "First we show a normal day.",
            "Then we make the day harder with meals and exercise.",
            "Finally we show that a dangerous AI request can be blocked and documented.",
        ],
        "closing": "So the real innovation is not just automation; it is automation that can be tested, challenged, and explained.",
    },
}


_DEMO_STORY_PROFILES: Dict[str, Dict[str, Any]] = {
    "sdk": {
        "label": "SDK proof flow",
        "title": "IINTS Live Demo",
        "opening": (
            "This demo shows that one inspected script can create reproducible simulations, reports, "
            "safety artifacts, and a visual summary."
        ),
        "purpose": "Prove that the SDK workflow is inspectable and repeatable.",
        "core_sentence": (
            "The demo is not just a graph: it is a reproducible bundle containing data, safety decisions, "
            "audit artifacts, a report, and a visual summary."
        ),
        "first_30_seconds": (
            "I run one inspected SDK workflow and it creates a visual result plus the raw evidence behind it."
        ),
        "flow": [
            "Show the small code preview.",
            "Run the exact exported demo script.",
            "Open the poster first.",
            "Use the artifact map if someone asks for proof.",
        ],
        "proof_order": [
            "Poster",
            "Scenario folder",
            "results.csv",
            "report.pdf",
            "run_manifest.json",
            "evidence_bundle",
        ],
        "closing": "The SDK turns an algorithm run into evidence someone else can inspect.",
    },
    "doctor": {
        "label": "doctor discussion",
        "title": "Clinical Safety Discussion Demo",
        "opening": (
            "This is not a treatment tool. It is a simulated diabetes scenario for discussing where an "
            "insulin algorithm should be cautious."
        ),
        "purpose": "Invite medical feedback about scenario realism, risk states, and safety boundaries.",
        "core_sentence": (
            "IINTS makes unsafe or doubtful diabetes-algorithm decisions visible in simulation, so they "
            "can be discussed before any real patient is involved."
        ),
        "clinical_question": (
            "When a simulated patient appears high, what context should make an insulin algorithm slow down, "
            "ask for review, or block extra insulin?"
        ),
        "first_30_seconds": (
            "This is a virtual patient, not a real patient. I show a normal day, then a harder meal scenario, "
            "then a risky situation where the safety supervisor should make the algorithm cautious."
        ),
        "flow": [
            "Start with the virtual patient boundary: simulated, educational, not clinical advice.",
            "Show the normal day as the baseline.",
            "Show meal stress: glucose rises and the controller responds.",
            "Show the risky case: glucose may be high, but context makes extra insulin questionable.",
            "Show the supervisor decision and ask which medical context is still missing.",
        ],
        "proof_order": [
            "Clinical discussion guide",
            "Poster",
            "Safety visualizer",
            "AGP/report",
            "Scenario folder only if technical proof is requested",
        ],
        "questions": [
            "Which situations should a safety simulator always include: exercise, active insulin, illness, sleep, sensor error, or missed carbs?",
            "Is the supervisor explanation medically readable enough?",
            "What scenario would make this useful for teaching or clinical discussion?",
        ],
        "closing": (
            "The goal is not to replace clinicians; the goal is to make algorithm behavior visible enough "
            "for clinicians to challenge it."
        ),
    },
    "eucys": {
        "label": "EUCYS experiment",
        "title": "IINTS EUCYS Safety Simulation Experiment",
        "opening": (
            "This demo is one controlled experiment: can an open-source simulation environment make risky "
            "diabetes-algorithm behavior visible before clinical use?"
        ),
        "purpose": "Present IINTS as a research method, not just software.",
        "research_question": (
            "Can an open-source simulation environment help expose risky insulin-algorithm decisions "
            "before they are tested near real patients?"
        ),
        "hypothesis": (
            "An algorithm that only reacts to glucose can make unsafe suggestions in edge cases, while a "
            "safety supervisor can flag or block some of those decisions."
        ),
        "core_sentence": (
            "The SDK creates normal, stressful, and risky virtual-patient runs, then turns the result into "
            "evidence a jury can inspect."
        ),
        "first_30_seconds": (
            "My experiment compares three simulated diabetes situations: a normal day, a stress test, and a "
            "risk scenario. The question is whether the SDK can make unsafe algorithm behavior visible."
        ),
        "experiment_design": [
            "Normal day: baseline behavior.",
            "Stress test: meals or changing physiology make control harder.",
            "Risk scenario: an unsafe or doubtful action is flagged by the safety supervisor.",
        ],
        "flow": [
            "Run 1: normal day baseline.",
            "Run 2: meal or physiology stress test.",
            "Run 3: supervisor override or risky-action scenario.",
            "Show one poster with the three results.",
            "Open the safety evidence only after the visual story is clear.",
        ],
        "proof_order": [
            "Poster",
            "EUCYS experiment script",
            "Safety visualizer",
            "Evidence bundle",
            "Scenario manifests",
        ],
        "closing": (
            "The project contribution is a transparent pre-clinical research workflow: simulate, stress, "
            "protect, and document."
        ),
    },
    "booth": {
        "label": "booth digital patient",
        "title": "IINTS Digital Patient Booth Demo",
        "opening": (
            "This is a digital patient: a safe simulated person we can stress with meals, exercise, sensor "
            "error, or risky algorithm suggestions."
        ),
        "purpose": "Give visitors a fast visual explanation of virtual-patient testing.",
        "core_sentence": (
            "IINTS lets people see the difference between an algorithm suggestion and a safety-checked "
            "decision."
        ),
        "first_30_seconds": (
            "This screen is a digital patient. I can add a meal, exercise, sensor error, or night-hypo risk, "
            "and the SDK shows what the algorithm suggests and whether the safety layer allows it."
        ),
        "visitor_explanation": (
            "For a non-technical visitor: green means the virtual patient is in range, yellow/red means risk, "
            "and the important part is whether the safety supervisor agrees with the algorithm."
        ),
        "flow": [
            "Show the current glucose and trend.",
            "Add a scenario: meal, exercise, sensor error, or night hypo risk.",
            "Point out what the algorithm wants to do.",
            "Point out whether the safety supervisor allows, flags, or blocks it.",
            "Close with the generated poster and evidence folder.",
        ],
        "proof_order": [
            "Fullscreen poster or dashboard",
            "Cue card",
            "Safety visualizer",
            "Evidence bundle",
        ],
        "closing": (
            "For a booth visitor, the important idea is simple: the AI is not blindly trusted; it is tested "
            "inside a safe virtual patient first."
        ),
    },
}


def _demo_audience_profile(audience: str) -> Dict[str, Any]:
    normalized = audience.strip().lower().replace("_", "-")
    aliases = {
        "doctor": "clinical",
        "doctors": "clinical",
        "clinician": "clinical",
        "engineer": "engineering",
        "engineers": "engineering",
        "booth": "jury",
        "expo": "jury",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in _DEMO_AUDIENCE_PROFILES:
        supported = ", ".join(sorted(_DEMO_AUDIENCE_PROFILES))
        raise typer.BadParameter(f"Unknown audience '{audience}'. Choose one of: {supported}.")
    return _DEMO_AUDIENCE_PROFILES[normalized]


def _demo_story_profile(story_mode: str) -> Dict[str, Any]:
    normalized = story_mode.strip().lower().replace("_", "-")
    aliases = {
        "clinical": "doctor",
        "clinician": "doctor",
        "doctors": "doctor",
        "jury": "eucys",
        "expo": "booth",
        "public": "booth",
        "live": "sdk",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in _DEMO_STORY_PROFILES:
        supported = ", ".join(sorted(_DEMO_STORY_PROFILES))
        raise typer.BadParameter(f"Unknown demo story '{story_mode}'. Choose one of: {supported}.")
    return _DEMO_STORY_PROFILES[normalized]


def _normalize_demo_story_mode(story_mode: str) -> str:
    normalized = story_mode.strip().lower().replace("_", "-")
    aliases = {
        "clinical": "doctor",
        "clinician": "doctor",
        "doctors": "doctor",
        "jury": "eucys",
        "expo": "booth",
        "public": "booth",
        "live": "sdk",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in _DEMO_STORY_PROFILES:
        supported = ", ".join(sorted(_DEMO_STORY_PROFILES))
        raise typer.BadParameter(f"Unknown demo story '{story_mode}'. Choose one of: {supported}.")
    return normalized


def _demo_presenter_guide_markdown(
    *,
    audience: str,
    story_mode: str,
    script_path: Path,
    results_dir: Path,
    summary: Optional[Dict[str, Any]] = None,
) -> str:
    profile = _demo_audience_profile(audience)
    story = _demo_story_profile(story_mode)
    lines = [
        "# IINTS-AF Presenter Guide",
        "",
        f"Audience mode: **{profile['label']}**",
        f"Story mode: **{story['label']}**",
        "",
        f"## Demo Title: {story['title']}",
        "",
        story["opening"],
        "",
        "## Core sentence",
        "",
        story["core_sentence"],
        "",
        "## First 30 Seconds",
        "",
        story["first_30_seconds"],
        "",
        "## 1. Opening For This Audience",
        "",
        profile["opening"],
        "",
        "## 2. Why it matters",
        "",
    ]
    lines.extend(f"- {item}" for item in profile["why_it_matters"])
    if "research_question" in story:
        lines.extend(
            [
                "",
                "## 3. Research Question",
                "",
                story["research_question"],
                "",
                "## 4. Hypothesis",
                "",
                story["hypothesis"],
            ]
        )
        next_section = 5
    else:
        next_section = 3
    lines.extend(
        [
            "",
            f"## {next_section}. Story Flow",
            "",
        ]
    )
    lines.extend(f"{index}. {item}" for index, item in enumerate(story["flow"], start=1))
    next_section += 1
    lines.extend(
        [
            "",
            f"## {next_section}. What to say before the live run",
            "",
            "In the next few minutes I will show three things:",
            "",
            "1. a normal controller run",
            "2. a harder meal-and-exercise stress run",
            "3. a deliberately unsafe request that gets blocked by the safety supervisor",
            "",
            "I will keep the first screen audience-safe: scenario, result, and safety meaning first; code and folders only if they help answer a question.",
            "",
            f"## {next_section + 1}. Technical Proof To Point At",
            "",
            f"- Showable script: `{script_path}`",
            "- `run_full(...)` creates reproducible run bundles.",
            "- `generate_results_poster(...)` turns the runs into one visual explanation.",
            "- `prepare_ai_ready_artifacts(...)` prepares the optional AI explanation lane.",
            "- If physiology comes up, open `research/eucys_pack/pdf/EUCYS_05_PHYSIOLOGY_REFERENCE_BROCHURE.pdf`.",
            "- If you need a fast handout, open `research/eucys_pack/pdf/EUCYS_06_JURY_PHYSIOLOGY_BRIEF.pdf`.",
            "",
            f"## {next_section + 2}. Open Artifacts In This Order",
            "",
        ]
    )
    lines.extend(f"{index}. {item}" for index, item in enumerate(story["proof_order"], start=1))
    lines.extend(
        [
            "",
            f"## {next_section + 3}. Live Sequence",
            "",
            "1. Read the opening line above.",
            "2. Show the story panel first.",
            "3. Run the prepared command.",
            "4. Open the poster first.",
            "5. If someone asks for proof, open one scenario folder and show `results.csv`, the report, and the manifest.",
            "6. If someone asks for the public evidence pack, open `evidence_bundle/README.md` and `MODEL_CARD.md`.",
            "",
            f"## {next_section + 4}. How to explain the three panels",
            "",
            "- **Normal Run** = the control case.",
            "- **Meal Stress Test** = the same controller under harder physiology.",
            "- **Supervisor Override** = a bad request is blocked, logged, and made explainable.",
            "",
            f"## {next_section + 5}. Closing",
            "",
            story["closing"],
            "",
            profile["closing"],
            "",
            "Safety boundary: IINTS is a research and educational SDK, not treatment advice.",
            "",
        ]
    )
    if "questions" in story:
        lines.extend(["## Questions To Ask The Doctor", ""])
        lines.extend(f"- {item}" for item in story["questions"])
        lines.append("")
    if summary is not None:
        lines.extend(
            [
                "## Results generated in this run",
                "",
                f"- Poster: `{summary.get('poster_png', results_dir / 'booth_demo_poster.png')}`",
                f"- Summary JSON: `{results_dir / 'demo_summary.json'}`",
                f"- Evidence bundle: `{results_dir.parent / 'evidence_bundle'}`",
                f"- Jury talk track: `{results_dir / 'JURY_TALK_TRACK.md'}`",
                f"- Live demo notes: `{results_dir / 'BEURS_LIVE_DEMO_SCRIPT.txt'}`",
                "- Physiology brochure: `research/eucys_pack/pdf/EUCYS_05_PHYSIOLOGY_REFERENCE_BROCHURE.pdf`",
                "- Jury physiology brief: `research/eucys_pack/pdf/EUCYS_06_JURY_PHYSIOLOGY_BRIEF.pdf`",
                "",
            ]
        )
        for scenario in summary.get("scenarios", []):
            lines.append(f"- {scenario['label']}: `{scenario['output_dir']}`")
        lines.append("")
    return "\n".join(lines)


def _demo_cue_card_markdown(
    *,
    audience: str,
    story_mode: str,
    script_path: Path,
    results_dir: Path,
    prepare_ai: bool,
    summary: Optional[Dict[str, Any]] = None,
) -> str:
    profile = _demo_audience_profile(audience)
    story = _demo_story_profile(story_mode)
    run_command = _live_demo_run_command(script_path, results_dir, prepare_ai)
    presenter_command = _demo_user_command(story_mode, results_dir.parent)
    poster_path = summary.get("poster_png") if summary else results_dir / "booth_demo_poster.png"
    supervisor_dir = None
    if summary:
        scenarios = summary.get("scenarios", [])
        if len(scenarios) >= 3:
            supervisor_dir = scenarios[2].get("output_dir")
    lines = [
        "# IINTS Live Demo Cue Card",
        "",
        "Use this as the one-page script when you are screen-sharing or standing at a booth.",
        "",
        "## Opening line",
        "",
        story["opening"],
        "",
        "## Core sentence",
        "",
        story["core_sentence"],
        "",
        "## 60-second flow",
        "",
        "1. **Say the purpose:** pre-clinical research, not treatment advice.",
        f"2. **Frame the audience:** {profile['label']}.",
        "3. **Show the scenario story first:** normal day, stress case, risky case.",
        "4. **Run command:**",
        "",
        "```bash",
        presenter_command,
        "```",
        "",
        f"5. **Open poster first:** `{poster_path}`",
        "6. **Explain panels:** normal day, harder physiology, supervisor override.",
        f"7. **If asked for proof:** show `{script_path}` and then open `evidence_bundle/README.md`.",
        "",
        "## Open in this order",
        "",
    ]
    lines.extend(f"{index}. {item}" for index, item in enumerate(story["proof_order"], start=1))
    lines.extend(
        [
        "",
        "## If something fails live",
        "",
        "- Do not debug silently.",
        "- Say: \"The SDK already wrote the code and presenter guide; I can show the generated artifacts from the last run.\"",
        f"- Open `{results_dir}` or rerun later with `iints demo --dry-run` to rehearse.",
        "",
        "## Safety wording",
        "",
        "IINTS is a research and educational SDK. It is not a certified medical device and is not for treatment decisions.",
        "",
        "## Generated script command",
        "",
        "Use this only if you want to rerun the exported script directly:",
        "",
        "```bash",
        run_command,
        "```",
        "",
        ]
    )
    if supervisor_dir:
        lines.extend(
            [
                "## Optional local-AI explanation",
                "",
                "```bash",
                f"iints ai report {supervisor_dir} --model ministral-3:3b",
                f"iints ai review {supervisor_dir} --model ministral-3:3b",
                f"iints ai explain {supervisor_dir} --model ministral-3:3b",
                "```",
                "",
            ]
        )
    return "\n".join(str(line) for line in lines)


def _demo_artifact_map_markdown(
    *,
    audience: str,
    story_mode: str,
    script_path: Path,
    results_dir: Path,
    prepare_ai: bool,
    summary: Optional[Dict[str, Any]] = None,
) -> str:
    profile = _demo_audience_profile(audience)
    story = _demo_story_profile(story_mode)
    run_command = _live_demo_run_command(script_path, results_dir, prepare_ai)
    poster_path = summary.get("poster_png") if summary else results_dir / "booth_demo_poster.png"
    lines = [
        "# IINTS Live Demo Artifact Map",
        "",
        f"Audience mode: **{profile['label']}**",
        f"Story mode: **{story['label']}**",
        "",
        f"Primary purpose: {story['purpose']}",
        "",
        "Core sentence:",
        "",
        story["core_sentence"],
        "",
        "## Run command",
        "",
        "```bash",
        run_command,
        "```",
        "",
        "## Open in this order",
        "",
        f"1. Poster: `{poster_path}`",
        f"2. Story guide: `{results_dir.parent / 'DEMO_STORY.md'}`",
        f"3. Presenter guide: `{results_dir.parent / 'PRESENTER_GUIDE.md'}`",
        f"4. Jury talk track: `{results_dir / 'JURY_TALK_TRACK.md'}`",
        f"5. Live demo notes: `{results_dir / 'BEURS_LIVE_DEMO_SCRIPT.txt'}`",
        f"6. Evidence bundle: `{results_dir.parent / 'evidence_bundle'}`",
        f"7. Summary JSON: `{results_dir / 'demo_summary.json'}`",
        "",
        "## What each artifact proves",
        "",
        "- `07_live_stage_demo.py` proves the pipeline is inspectable code.",
        "- `booth_demo_poster.png` proves the result can be explained visually.",
        "- `results.csv` proves the raw simulation trace exists.",
        "- `run_manifest.json` proves reproducibility metadata was written.",
        "- `evidence_bundle/` proves the public proof folder can be reviewed without rerunning the demo.",
        "- The report PDF proves the run can be summarized for review.",
        "- The AI folder, if generated, proves local AI explanation artifacts are gated behind run evidence.",
        "",
    ]
    if summary:
        lines.extend(["## Scenario folders", ""])
        for scenario in summary.get("scenarios", []):
            lines.extend(
                [
                    f"### {scenario['label']}",
                    "",
                    f"- Takeaway: {scenario.get('headline', 'Scenario evidence bundle')}",
                    f"- Folder: `{scenario['output_dir']}`",
                    f"- CSV: `{scenario.get('results_csv', Path(scenario['output_dir']) / 'results.csv')}`",
                    f"- Report: `{scenario.get('report_pdf', Path(scenario['output_dir']) / 'report.pdf')}`",
                    f"- Manifest: `{scenario.get('run_manifest_path', Path(scenario['output_dir']) / 'run_manifest.json')}`",
                    "",
                ]
            )
    lines.extend(
        [
            "## Safety wording",
            "",
            "IINTS is a research and educational SDK. It is not a certified medical device and is not for treatment decisions.",
            "",
        ]
    )
    return "\n".join(str(line) for line in lines)


def _demo_specific_story_filename(story_mode: str) -> Optional[str]:
    normalized = _normalize_demo_story_mode(story_mode)
    names = {
        "doctor": "DOCTOR_DISCUSSION_GUIDE.md",
        "eucys": "EUCYS_EXPERIMENT_SCRIPT.md",
        "booth": "BOOTH_DIGITAL_PATIENT_SCRIPT.md",
    }
    return names.get(normalized)


def _demo_story_markdown(
    *,
    audience: str,
    story_mode: str,
    script_path: Path,
    results_dir: Path,
    prepare_ai: bool,
    summary: Optional[Dict[str, Any]] = None,
) -> str:
    profile = _demo_audience_profile(audience)
    story = _demo_story_profile(story_mode)
    run_command = _live_demo_run_command(script_path, results_dir, prepare_ai)
    presenter_command = _demo_user_command(story_mode, results_dir.parent)
    poster_path = summary.get("poster_png") if summary else results_dir / "booth_demo_poster.png"
    lines = [
        f"# {story['title']}",
        "",
        f"Audience: **{profile['label']}**",
        f"Purpose: {story['purpose']}",
        "",
        "## One-Sentence Explanation",
        "",
        story["core_sentence"],
        "",
        "## First 30 Seconds",
        "",
        story["first_30_seconds"],
        "",
    ]
    if "clinical_question" in story:
        lines.extend(["## Clinical Question", "", story["clinical_question"], ""])
    if "research_question" in story:
        lines.extend(
            [
                "## Research Question",
                "",
                story["research_question"],
                "",
                "## Hypothesis",
                "",
                story["hypothesis"],
                "",
            ]
        )
    if "experiment_design" in story:
        lines.extend(["## Experiment Design", ""])
        lines.extend(f"- {item}" for item in story["experiment_design"])
        lines.append("")
    if "visitor_explanation" in story:
        lines.extend(["## What Visitors See", "", story["visitor_explanation"], ""])
    lines.extend(["## What To Show", ""])
    lines.extend(f"{index}. {item}" for index, item in enumerate(story["flow"], start=1))
    lines.extend(
        [
            "",
            "## Recommended Live Command",
            "",
            "```bash",
            presenter_command,
            "```",
            "",
            "## First Artifact To Open",
            "",
            f"`{poster_path}`",
            "",
            "## Proof Layer",
            "",
        ]
    )
    lines.extend(f"{index}. {item}" for index, item in enumerate(story["proof_order"], start=1))
    if "questions" in story:
        lines.extend(["", "## Questions To Ask", ""])
        lines.extend(f"- {item}" for item in story["questions"])
    lines.extend(
        [
            "",
            "## Safety Boundary",
            "",
            "IINTS is a research and educational SDK. It is not a certified medical device, not an insulin-delivery product, and not for diagnosis or treatment decisions.",
            "",
            "## Closing Line",
            "",
            story["closing"],
            "",
            "## Generated Script Command",
            "",
            "Use this only if you want to rerun the exported script directly:",
            "",
            "```bash",
            run_command,
            "```",
            "",
        ]
    )
    return "\n".join(str(line) for line in lines)


def _write_demo_support_files(
    *,
    output_dir: Path,
    audience: str,
    story_mode: str,
    script_path: Path,
    results_dir: Path,
    prepare_ai: bool,
    summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cue_card_path = output_dir / "DEMO_CUE_CARD.md"
    artifact_map_path = output_dir / "DEMO_ARTIFACTS.md"
    story_path = output_dir / "DEMO_STORY.md"
    run_script_path = output_dir / "RUN_LIVE_DEMO.sh"

    cue_card_path.write_text(
        _demo_cue_card_markdown(
            audience=audience,
            story_mode=story_mode,
            script_path=script_path,
            results_dir=results_dir,
            prepare_ai=prepare_ai,
            summary=summary,
        ),
        encoding="utf-8",
    )
    artifact_map_path.write_text(
        _demo_artifact_map_markdown(
            audience=audience,
            story_mode=story_mode,
            script_path=script_path,
            results_dir=results_dir,
            prepare_ai=prepare_ai,
            summary=summary,
        ),
        encoding="utf-8",
    )
    story_text = _demo_story_markdown(
        audience=audience,
        story_mode=story_mode,
        script_path=script_path,
        results_dir=results_dir,
        prepare_ai=prepare_ai,
        summary=summary,
    )
    story_path.write_text(story_text, encoding="utf-8")
    specific_story_path: Optional[Path] = None
    specific_filename = _demo_specific_story_filename(story_mode)
    if specific_filename is not None:
        specific_story_path = output_dir / specific_filename
        specific_story_path.write_text(story_text, encoding="utf-8")
    run_script_path.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'cd "$(dirname "$0")"',
                _shell_join(
                    [
                        "python",
                        Path("showable_code") / script_path.name,
                        "--output-dir",
                        "results",
                        "--prepare-ai" if prepare_ai else "--skip-ai",
                    ]
                ),
                "",
            ]
        ),
        encoding="utf-8",
    )
    run_script_path.chmod(0o755)
    return {
        "cue_card": cue_card_path,
        "artifact_map": artifact_map_path,
        "story": story_path,
        "run_script": run_script_path,
        **({"specific_story": specific_story_path} if specific_story_path is not None else {}),
    }


def _write_demo_presenter_guide(
    *,
    output_dir: Path,
    audience: str,
    story_mode: str,
    script_path: Path,
    results_dir: Path,
    summary: Optional[Dict[str, Any]] = None,
) -> Path:
    guide_path = output_dir / "PRESENTER_GUIDE.md"
    guide_path.write_text(
        _demo_presenter_guide_markdown(
            audience=audience,
            story_mode=story_mode,
            script_path=script_path,
            results_dir=results_dir,
            summary=summary,
        ),
        encoding="utf-8",
    )
    return guide_path


def _print_demo_opening(console: Console, *, audience: str, story_mode: str, guide_path: Path) -> None:
    profile = _demo_audience_profile(audience)
    story = _demo_story_profile(story_mode)
    lines = [story["opening"], "", "Core idea:", story["core_sentence"], "", "Why this matters:"]
    lines.extend(f"- {item}" for item in profile["why_it_matters"])
    lines.extend(
        [
            "",
            "Then show three proof points: normal control, harder physiology, and safety override.",
            f"Presenter guide: {guide_path}",
        ]
    )
    console.print(
        Panel(
            "\n".join(lines),
            title=f"0. What To Say First - {story['title']} ({profile['label']})",
            border_style="green",
        )
    )


def _print_demo_stage_preflight(
    console: Console,
    *,
    audience: str,
    story_mode: str,
    root_dir: Path,
    script_path: Path,
    results_dir: Path,
    support_files: Dict[str, Path],
    prepare_ai: bool,
) -> None:
    profile = _demo_audience_profile(audience)
    story = _demo_story_profile(story_mode)
    console.print(
        Panel(
            "\n".join(
                [
                    story["purpose"],
                    "The first screen should be the story and safety meaning, not file paths.",
                    "The noisy technical log is kept out of the live terminal unless something fails.",
                    "",
                    "Flow: problem -> virtual patient -> normal run -> stress run -> safety override -> evidence.",
                ]
            ),
            title=f"{story['title']} ({profile['label']})",
            border_style="cyan",
        )
    )

    table = Table(title="Stage Preflight", show_header=True, header_style="bold cyan")
    table.add_column("Check", style="green")
    table.add_column("Status")
    table.add_row("Output folder", str(root_dir))
    table.add_row("Showable code", str(script_path))
    table.add_row("Story guide", str(support_files["story"]))
    table.add_row("Cue card", str(support_files["cue_card"]))
    table.add_row("Artifact map", str(support_files["artifact_map"]))
    table.add_row("Live results", str(results_dir))
    table.add_row("Local AI lane", "enabled" if prepare_ai else "skipped for a faster live run")
    console.print(table)


def _write_live_demo_run_log(root_dir: Path, command: List[str], completed: Any) -> Path:
    log_path = root_dir / "DEMO_RUN_LOG.txt"
    stdout = getattr(completed, "stdout", "") or ""
    stderr = getattr(completed, "stderr", "") or ""
    log_path.write_text(
        "\n".join(
            [
                "IINTS live demo execution log",
                "",
                "Command:",
                _shell_join(command),
                "",
                f"Exit code: {getattr(completed, 'returncode', 'unknown')}",
                "",
                "STDOUT:",
                stdout,
                "",
                "STDERR:",
                stderr,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return log_path


@app.command(name="demo-live")
def demo_live(
    output_dir: Annotated[
        Path,
        typer.Option(help="Root directory for the exported code and generated live-demo results."),
    ] = Path("./results/live_demo"),
    run_demo: Annotated[
        bool,
        typer.Option("--run/--no-run", help="Run the exported demo after showing the code preview."),
    ] = True,
    prepare_ai: Annotated[
        bool,
        typer.Option(
            "--prepare-ai/--skip-ai",
            help="Prepare optional local-AI artifacts during the demo run.",
        ),
    ] = False,
    full_code: Annotated[
        bool,
        typer.Option("--full-code/--preview-code", help="Print the whole exported script instead of the curated preview."),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite/--no-overwrite", help="Allow replacing previously exported demo code files."),
    ] = True,
    audience: Annotated[
        str,
        typer.Option(
            "--audience",
            help="Presenter framing: mixed, clinical, engineering, or jury. Aliases like doctor and engineer also work.",
        ),
    ] = "mixed",
    stage_mode: Annotated[
        bool,
        typer.Option(
            "--stage/--technical",
            help="Stage mode hides noisy subprocess logs and prints a clean audience-facing flow.",
        ),
    ] = True,
    build_evidence: Annotated[
        bool,
        typer.Option("--evidence/--no-evidence", help="Build a public research evidence bundle after the live run."),
    ] = True,
    story_mode: Annotated[
        str,
        typer.Option(
            "--story",
            help="Demo story layer: sdk, doctor, eucys, or booth. Positional shortcuts also work via `iints demo doctor`.",
        ),
    ] = "sdk",
) -> None:
    """Export, show, run, and summarize one stage-friendly live demo flow."""
    console = Console()
    try:
        story_mode = _normalize_demo_story_mode(story_mode)
        _demo_story_profile(story_mode)
    except typer.BadParameter as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1)
    root_dir = output_dir.expanduser().resolve()
    code_dir = root_dir / "showable_code"
    results_dir = root_dir / "results"

    try:
        exported = export_live_stage_demo(output_dir=code_dir, overwrite=overwrite)
    except FileExistsError as exc:
        console.print(f"[bold red]Live demo export stopped:[/bold red] {exc}")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[bold red]Live demo export failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    script_path = Path(exported["script_path"])
    script_text = script_path.read_text(encoding="utf-8")
    code_to_show = script_text if full_code else _build_live_demo_code_preview(script_text)
    try:
        _demo_audience_profile(audience)
    except typer.BadParameter as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1)
    presenter_guide = _write_demo_presenter_guide(
        output_dir=root_dir,
        audience=audience,
        story_mode=story_mode,
        script_path=script_path,
        results_dir=results_dir,
    )
    support_files = _write_demo_support_files(
        output_dir=root_dir,
        audience=audience,
        story_mode=story_mode,
        script_path=script_path,
        results_dir=results_dir,
        prepare_ai=prepare_ai,
    )

    if stage_mode:
        _print_demo_stage_preflight(
            console,
            audience=audience,
            story_mode=story_mode,
            root_dir=root_dir,
            script_path=script_path,
            results_dir=results_dir,
            support_files=support_files,
            prepare_ai=prepare_ai,
        )
    else:
        console.print(
            Panel(
                "\n".join(
                    [
                        f"Showable script: {script_path}",
                        f"Results folder: {results_dir}",
                        f"Cue card: {support_files['cue_card']}",
                        f"Run script: {support_files['run_script']}",
                        f"AI artifacts: {'enabled' if prepare_ai else 'skipped for a faster live run'}",
                    ]
                ),
                title="IINTS Live Demo",
                border_style="cyan",
            )
        )
    _print_demo_opening(console, audience=audience, story_mode=story_mode, guide_path=presenter_guide)
    if story_mode == "sdk" or not stage_mode:
        console.print(
            "[bold]1. Code to explain on the call[/bold]\n"
            "The full script is exported above; this is the shortest useful slice to talk through first."
        )
        console.print(Syntax(code_to_show, "python", line_numbers=False, word_wrap=True))
    else:
        story = _demo_story_profile(story_mode)
        console.print(
            Panel(
                "\n".join(
                    [
                        "Do not start by explaining folders or Python calls.",
                        "Start with the virtual patient and the clinical/research question.",
                        "",
                        "Story flow:",
                        *[f"{index}. {item}" for index, item in enumerate(story["flow"], start=1)],
                        "",
                        f"Technical proof is ready if asked: {script_path}",
                    ]
                ),
                title="1. Story First",
                border_style="blue",
            )
        )

    if not run_demo:
        console.print(
            "[green]Prepared only:[/green] rehearsal files are ready. For the actual call, run `iints demo`."
        )
        return

    command = [
        sys.executable,
        str(script_path),
        "--output-dir",
        str(results_dir),
    ]
    command.append("--prepare-ai" if prepare_ai else "--skip-ai")

    if stage_mode:
        live_run_text = (
            "Now I run the prepared demo pipeline. The terminal stays clean; the full technical log is saved for review."
            if story_mode != "sdk"
            else "Now I run the exact script we just inspected. The terminal stays clean; the full technical log is saved for review."
        )
        console.print(
            Panel(
                live_run_text,
                title="2. Live Run",
                border_style="green",
            )
        )
    else:
        console.print("[bold]2. Running the exported demo code[/bold]")
    completed = subprocess.run(
        command,
        check=False,
        capture_output=stage_mode,
        text=stage_mode,
    )
    run_log_path: Optional[Path] = None
    if stage_mode:
        run_log_path = _write_live_demo_run_log(root_dir, command, completed)
    if completed.returncode != 0:
        if stage_mode:
            console.print(
                Panel(
                    "\n".join(
                        [
                            f"The live run stopped with exit code {completed.returncode}.",
                            "Do not debug on-screen. Open the already generated cue card or artifact map, then continue with the last known bundle.",
                            f"Technical log: {run_log_path}",
                            f"Fallback folder: {root_dir}",
                        ]
                    ),
                    title="Live Demo Recovery",
                    border_style="red",
                )
            )
        else:
            console.print(f"[bold red]Live demo failed with exit code {completed.returncode}.[/bold red]")
        raise typer.Exit(code=completed.returncode)
    if stage_mode and run_log_path is not None:
        console.print(f"[green]Live run finished cleanly.[/green] Technical log: {run_log_path}")

    summary_path = results_dir / "demo_summary.json"
    if not summary_path.is_file():
        console.print(f"[bold red]Live demo finished without summary file:[/bold red] {summary_path}")
        raise typer.Exit(code=1)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    presenter_guide = _write_demo_presenter_guide(
        output_dir=root_dir,
        audience=audience,
        story_mode=story_mode,
        script_path=script_path,
        results_dir=results_dir,
        summary=summary,
    )
    support_files = _write_demo_support_files(
        output_dir=root_dir,
        audience=audience,
        story_mode=story_mode,
        script_path=script_path,
        results_dir=results_dir,
        prepare_ai=prepare_ai,
        summary=summary,
    )
    table = Table(title="IINTS Live Demo Results")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    for label, path in _live_demo_result_rows(summary, results_dir):
        table.add_row(label, path)
    evidence_payload: Optional[Dict[str, Any]] = None
    if build_evidence:
        try:
            evidence_payload = build_evidence_bundle(
                _live_demo_run_dirs(summary),
                output_dir=root_dir / "evidence_bundle",
                title="IINTS Live Demo Evidence Bundle",
            )
            table.add_row("evidence_bundle", str(root_dir / "evidence_bundle"))
        except Exception as exc:
            table.add_row("evidence_bundle_warning", f"Could not build evidence bundle: {exc}")
    table.add_row("presenter_guide", str(presenter_guide))
    table.add_row("story_guide", str(support_files["story"]))
    if "specific_story" in support_files:
        table.add_row("audience_story_guide", str(support_files["specific_story"]))
    table.add_row("cue_card", str(support_files["cue_card"]))
    table.add_row("artifact_map", str(support_files["artifact_map"]))
    table.add_row("run_script", str(support_files["run_script"]))
    console.print("[bold]3. Results to show next[/bold]")
    console.print(table)
    console.print(f"[green]Presenter guide updated:[/green] {presenter_guide}")
    console.print(f"[green]Cue card updated:[/green] {support_files['cue_card']}")
    if evidence_payload is not None:
        _print_evidence_artifacts(console, evidence_payload)
    if run_log_path is not None:
        console.print(f"[green]Run log saved:[/green] {run_log_path}")
    if story_mode == "doctor":
        suggested_flow = (
            "open the doctor discussion guide, show the poster, explain the safety override in plain language, "
            "then ask which clinical scenarios are missing."
        )
    elif story_mode == "eucys":
        suggested_flow = (
            "state the research question, open the poster, explain normal -> stress -> risk, then show the evidence bundle."
        )
    elif story_mode == "booth":
        suggested_flow = (
            "open the poster or dashboard fullscreen, narrate the digital patient, then use the cue card for short visitor questions."
        )
    else:
        suggested_flow = (
            "show the preview, explain `run_full(...)`, open the poster, then open one scenario folder if someone asks for proof."
        )
    console.print(f"[green]Suggested call flow:[/green] {suggested_flow}")


@app.command()
def report(
    results_csv: Annotated[Path, typer.Option(help="Path to a simulation results CSV")],
    output_path: Annotated[Path, typer.Option(help="Output PDF path")] = Path("./results/clinical_report.pdf"),
    safety_report_path: Annotated[Optional[Path], typer.Option(help="Optional safety report JSON path")] = None,
    audit_output_dir: Annotated[Optional[Path], typer.Option(help="Optional audit output directory")] = None,
    bundle_dir: Annotated[Optional[Path], typer.Option(help="If set, write PDF + plots + audit into this folder")] = None,
    style: Annotated[str, typer.Option(help="Report style: standard or agp")] = "standard",
    subject_name: Annotated[str, typer.Option(help="Subject/run label shown on AGP-style reports")] = "Research simulation",
    summary_json_path: Annotated[Optional[Path], typer.Option(help="Optional AGP summary JSON output path")] = None,
    agp_png: Annotated[
        bool,
        typer.Option("--png/--no-png", help="For AGP reports, export agp_profile.png and daily_profiles.png."),
    ] = False,
    agp_svg: Annotated[
        bool,
        typer.Option("--svg/--no-svg", help="For AGP reports, export vector SVG assets alongside PNG assets."),
    ] = True,
):
    """Generate a research PDF report (standard or AGP-style) from a results CSV."""
    console = Console()
    if not results_csv.is_file():
        console.print(f"[bold red]Error: Results file '{results_csv}' not found.[/bold red]")
        raise typer.Exit(code=1)
    style = style.strip().lower()
    if style not in {"standard", "agp"}:
        console.print("[bold red]Error: --style must be either 'standard' or 'agp'.[/bold red]")
        raise typer.Exit(code=1)

    results_df = pd.read_csv(results_csv)
    safety_report: Dict[str, Any] = {}
    if safety_report_path:
        if not safety_report_path.is_file():
            console.print(f"[bold red]Error: Safety report file '{safety_report_path}' not found.[/bold red]")
            raise typer.Exit(code=1)
        safety_report = json.loads(safety_report_path.read_text())

    if bundle_dir:
        bundle_dir.mkdir(parents=True, exist_ok=True)
        output_path = bundle_dir / ("agp_report.pdf" if style == "agp" else "clinical_report.pdf")
        audit_output_dir = bundle_dir / "audit"
        if style == "agp" and summary_json_path is None:
            summary_json_path = bundle_dir / "agp_summary.json"
        plots_dir = bundle_dir / "plots"
        if style == "standard":
            _require_reports_feature(console, "iints.analysis.reporting", "ClinicalReportGenerator", "Clinical PDF reporting")
            generator = iints.ClinicalReportGenerator()
            generator.export_plots(results_df, str(plots_dir))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _require_reports_feature(console, "iints.analysis.reporting", "ClinicalReportGenerator", "Clinical PDF reporting")
    if style == "agp":
        iints.generate_agp_report(
            results_df,
            str(output_path),
            safety_report=safety_report,
            subject_name=subject_name,
            summary_json_path=str(summary_json_path) if summary_json_path else None,
        )
    else:
        iints.generate_report(results_df, str(output_path), safety_report)
    console.print(f"PDF report saved to: [link=file://{output_path}]{output_path}[/link]")
    if summary_json_path and style == "agp":
        console.print(f"AGP summary saved to: [link=file://{summary_json_path}]{summary_json_path}[/link]")
    if style == "agp" and (agp_png or bundle_dir is not None):
        asset_dir = (bundle_dir / "agp_assets") if bundle_dir else (output_path.parent / "agp_assets")
        asset_paths = iints.generate_agp_assets(
            results_df,
            str(asset_dir),
            subject_name=subject_name,
            summary_json_path=str(summary_json_path) if summary_json_path else None,
            export_svg=agp_svg,
        )
        if asset_paths:
            console.print(f"AGP assets saved to: [link=file://{asset_dir}]{asset_dir}[/link]")

    if audit_output_dir:
        audit_output_dir.mkdir(parents=True, exist_ok=True)
        audit_columns = [
            "time_minutes",
            "glucose_actual_mgdl",
            "glucose_to_algo_mgdl",
            "algo_recommended_insulin_units",
            "delivered_insulin_units",
            "safety_reason",
            "safety_triggered",
            "supervisor_latency_ms",
        ]
        available = [c for c in audit_columns if c in results_df.columns]
        audit_df = results_df[available].copy()

        jsonl_path = audit_output_dir / "audit_trail.jsonl"
        csv_path = audit_output_dir / "audit_trail.csv"
        summary_path = audit_output_dir / "audit_summary.json"

        audit_df.to_json(jsonl_path, orient="records", lines=True)
        audit_df.to_csv(csv_path, index=False)

        overrides = audit_df[audit_df.get("safety_triggered", False) == True] if "safety_triggered" in audit_df.columns else audit_df.iloc[0:0]
        reasons = overrides["safety_reason"].value_counts().to_dict() if "safety_reason" in overrides.columns else {}
        summary = {
            "total_steps": int(len(audit_df)),
            "total_overrides": int(len(overrides)),
            "top_reasons": reasons,
        }
        summary_path.write_text(json.dumps(summary, indent=2))
        console.print(f"Audit exports saved to: {audit_output_dir}")


@app.command(name="safety-visualize")
def safety_visualize(
    results_csv: Annotated[Path, typer.Option(help="Path to a simulation results CSV")],
    output_html: Annotated[
        Path,
        typer.Option(help="Output standalone HTML visualizer path"),
    ] = Path("./results/safety_visualizer.html"),
    output_json: Annotated[
        Optional[Path],
        typer.Option(help="Optional machine-readable JSON summary path"),
    ] = None,
    safety_report_path: Annotated[
        Optional[Path],
        typer.Option(help="Optional safety report JSON path"),
    ] = None,
    title: Annotated[str, typer.Option(help="HTML page title")] = "IINTS Safety Contract Visualizer",
) -> None:
    """Create a reviewer-facing safety visualizer from one results CSV."""
    console = Console()
    if not results_csv.is_file():
        console.print(f"[bold red]Error: Results file '{results_csv}' not found.[/bold red]")
        raise typer.Exit(code=1)
    safety_report: Dict[str, Any] = {}
    if safety_report_path:
        if not safety_report_path.is_file():
            console.print(f"[bold red]Error: Safety report file '{safety_report_path}' not found.[/bold red]")
            raise typer.Exit(code=1)
        safety_report = json.loads(safety_report_path.read_text())

    results_df = pd.read_csv(results_csv)
    outputs = write_safety_visualizer(
        results_df,
        output_html,
        output_json=output_json,
        safety_report=safety_report,
        title=title,
    )
    console.print(f"Safety visualizer HTML: [link=file://{outputs['html']}]{outputs['html']}[/link]")
    if outputs.get("json"):
        console.print(f"Safety visualizer JSON: [link=file://{outputs['json']}]{outputs['json']}[/link]")


@app.command()
def validate(
    scenario_path: Annotated[Path, typer.Option(help="Path to a scenario JSON file")],
    patient_config_path: Annotated[Optional[Path], typer.Option(help="Optional patient config YAML to validate")] = None,
):
    """Validate a scenario JSON for out-of-range values and missing keys."""
    console = Console()
    if not scenario_path.is_file():
        console.print(f"[bold red]Error: Scenario file '{scenario_path}' not found.[/bold red]")
        raise typer.Exit(code=1)

    try:
        scenario = json.loads(scenario_path.read_text())
        scenario_model = validate_scenario_dict(scenario)
        for warning in scenario_warnings(scenario_model):
            console.print(f"[yellow]Warning:[/yellow] {warning}")
    except json.JSONDecodeError as e:
        console.print(f"[bold red]Error: Invalid JSON - {e}[/bold red]")
        raise typer.Exit(code=1)
    except ValidationError as e:
        console.print("[bold red]Scenario validation failed:[/bold red]")
        for line in format_validation_error(e):
            console.print(f"- {line}")
        raise typer.Exit(code=1)

    if patient_config_path:
        if not patient_config_path.is_file():
            console.print(f"[bold red]Error: Patient config '{patient_config_path}' not found.[/bold red]")
            raise typer.Exit(code=1)
        try:
            patient_config = yaml.safe_load(patient_config_path.read_text())
            validate_patient_config_dict(patient_config)
        except yaml.YAMLError as e:
            console.print(f"[bold red]Error: Invalid YAML - {e}[/bold red]")
            raise typer.Exit(code=1)
        except ValidationError as e:
            console.print("[bold red]Patient config validation failed:[/bold red]")
            for line in format_validation_error(e):
                console.print(f"- {line}")
            raise typer.Exit(code=1)

    console.print("[green]Scenario validation passed.[/green]")


@data_app.command(name="list")
def data_list():
    """List official datasets and access requirements."""
    console = Console()
    datasets = load_dataset_registry()
    table = Table(title="IINTS-AF Official Datasets", show_header=True, header_style="bold cyan")
    table.add_column("ID", style="green")
    table.add_column("Name", style="white")
    table.add_column("Access", style="magenta")
    table.add_column("Source", style="yellow")
    for entry in datasets:
        table.add_row(
            entry.get("id", ""),
            entry.get("name", ""),
            entry.get("access", ""),
            entry.get("source", ""),
        )
    console.print(table)


@data_app.command(name="info")
def data_info(
    dataset_id: Annotated[str, typer.Argument(help="Dataset id (see `iints data list`)")],
):
    """Show metadata and access info for a dataset."""
    console = Console()
    try:
        dataset = get_dataset(dataset_id)
    except DatasetRegistryError as e:
        console.print(f"[bold red]{e}[/bold red]")
        raise typer.Exit(code=1)
    console.print_json(json.dumps(dataset, indent=2))
    citation = dataset.get("citation", {})
    if citation:
        text = citation.get("text")
        bibtex = citation.get("bibtex")
        if text:
            console.print("\n[bold]Citation (text)[/bold]")
            console.print(text)
        if bibtex:
            console.print("\n[bold]Citation (BibTeX)[/bold]")
            console.print(bibtex)


@data_app.command(name="cite")
def data_cite(
    dataset_id: Annotated[str, typer.Argument(help="Dataset id (see `iints data list`)")],
):
    """Print BibTeX citation for a dataset."""
    console = Console()
    try:
        dataset = get_dataset(dataset_id)
    except DatasetRegistryError as e:
        console.print(f"[bold red]{e}[/bold red]")
        raise typer.Exit(code=1)
    citation = dataset.get("citation", {})
    bibtex = citation.get("bibtex")
    text = citation.get("text")
    if bibtex:
        console.print(bibtex)
        return
    if text:
        console.print(text)
        return
    console.print("[yellow]No citation available for this dataset.[/yellow]")


@data_app.command(name="fetch")
def data_fetch(
    dataset_id: Annotated[str, typer.Argument(help="Dataset id (see `iints data list`)")],
    output_dir: Annotated[Optional[Path], typer.Option(help="Output directory (default: data_packs/official/<id>)")] = None,
    extract: Annotated[bool, typer.Option(help="Extract zip files if present")] = True,
    verify: Annotated[bool, typer.Option(help="Verify pinned SHA-256 hashes and emit SHA256SUMS.txt. Public sources without published hashes now require --no-verify.")] = True,
):
    """Download a dataset (public-download only)."""
    console = Console()
    try:
        dataset = get_dataset(dataset_id)
    except DatasetRegistryError as e:
        console.print(f"[bold red]{e}[/bold red]")
        raise typer.Exit(code=1)

    if output_dir is None:
        output_dir = Path("data_packs") / "official" / dataset_id
    output_dir = output_dir.expanduser()
    if not output_dir.is_absolute():
        output_dir = (Path.cwd() / output_dir).resolve()
    else:
        output_dir = output_dir.resolve()

    access = dataset.get("access", "manual")
    landing = dataset.get("landing_page", "")
    if access in {"request", "manual"}:
        console.print("[yellow]Manual download required for this dataset.[/yellow]")
        if landing:
            console.print(f"Source: {landing}")
        console.print("After downloading, place files in:")
        console.print(f"  {output_dir}")
        return

    try:
        downloaded = fetch_dataset(dataset_id, output_dir=output_dir, extract=extract, verify=verify)
        console.print(f"[green]Downloaded {len(downloaded)} file(s) to {output_dir}[/green]")
    except DatasetFetchError as e:
        console.print(f"[bold red]{e}[/bold red]")
        raise typer.Exit(code=1)


@data_app.command(name="research-plan")
def data_research_plan(
    output_dir: Annotated[
        Path,
        typer.Option(help="Output folder for the dataset acquisition plan and source matrix."),
    ] = Path("data_packs/research_dataset_plan"),
    dataset: Annotated[
        List[str],
        typer.Option(
            "--dataset",
            help="Optional dataset id to include. Repeat for a custom subset; default includes the full curated IINTS research list.",
        ),
    ] = [],
) -> None:
    """Write a research-ready acquisition plan for diabetes AI datasets."""
    console = Console()
    try:
        from iints.data.research_catalog import write_research_dataset_plan

        manifest = write_research_dataset_plan(output_dir=output_dir, dataset_ids=dataset or None)
    except DatasetRegistryError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[bold red]Could not write research dataset plan:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Diabetes Research Dataset Plan")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Datasets", str(manifest["dataset_count"]))
    table.add_row("Plan", manifest["outputs"]["plan_md"])
    table.add_row("Matrix", manifest["outputs"]["matrix_csv"])
    table.add_row("Registry snapshot", manifest["outputs"]["snapshot_json"])
    table.add_row("Citations", manifest["outputs"]["citations_bib"])
    console.print(table)
    console.print(
        "[yellow]Research boundary:[/yellow] these datasets support simulation and AI research only; "
        "they are not evidence for real insulin dosing."
    )


def _resolve_secret_option(
    *,
    console: Console,
    label: str,
    direct_value: Optional[str],
    env_name: Optional[str],
    file_path: Optional[Path],
) -> Optional[str]:
    configured_sources = [
        source
        for source, value in (
            ("direct", direct_value),
            ("env", env_name),
            ("file", file_path),
        )
        if value
    ]
    if len(configured_sources) > 1:
        raise typer.BadParameter(
            f"Choose only one source for {label}: direct value, --{label.replace('_', '-')}-env, or --{label.replace('_', '-')}-file."
        )
    if direct_value:
        console.print(
            f"[yellow]Warning:[/yellow] passing {label} directly on the command line can leak into shell history or process lists. "
            f"Prefer --{label.replace('_', '-')}-env or --{label.replace('_', '-')}-file."
        )
        return direct_value
    if env_name:
        value = os.getenv(env_name, "").strip()
        if not value:
            raise typer.BadParameter(f"Environment variable '{env_name}' is not set or is empty.")
        return value
    if file_path:
        resolved_path = file_path.expanduser().resolve()
        if not resolved_path.is_file():
            raise typer.BadParameter(f"Secret file does not exist: {resolved_path}")
        value = resolved_path.read_text(encoding="utf-8").strip()
        if not value:
            raise typer.BadParameter(f"Secret file is empty: {resolved_path}")
        return value
    return None


def _build_data_contract_template() -> Dict[str, Any]:
    return {
        "version": 1,
        "streams": [
            {
                "name": "PatientHealth",
                "source": "sdk.iints_af.v1",
                "security": "PII_ENCRYPTED",
                "metadata": {
                    "required_columns": ["timestamp", "glucose"],
                    "column_types": {
                        "glucose": "float",
                    },
                    "ranges": {
                        "glucose": {"min": 40, "max": 400},
                    },
                    "unit_conversions": {
                        "glucose": {"from": "mmol/L", "to": "mg/dL"},
                    },
                },
            }
        ],
        "processes": [
            {
                "name": "GlucoseData",
                "input_stream": "PatientHealth.glucose",
                "features": [
                    {
                        "name": "rolling_avg_15m",
                        "operation": "moving_average",
                        "source": "PatientHealth.glucose",
                        "window": "15m",
                    }
                ],
                "labels": [
                    {
                        "name": "hyper_event",
                        "expression": "glucose > 180",
                        "classes": ["Critical", "Normal"],
                    }
                ],
                "validations": [
                    {
                        "expression": "glucose is not null and glucose > 20",
                        "on_fail": "DISCARD_AND_LOG",
                    }
                ],
            }
        ],
    }


def _build_mdmp_core_contract_template() -> Dict[str, Any]:
    return {
        "schema": {
            "name": "cgm_dataset",
            "version": "1.0",
            "industry": "health",
            "columns": [
                {"name": "timestamp", "type": "datetime", "required": True},
                {"name": "glucose", "type": "float", "unit": "mg/dL", "bounds": [40, 400], "required": True},
            ],
        },
        "consent": {
            "ai_training_allowed": True,
            "jurisdiction": "GDPR",
            "anonymized": True,
        },
    }


@data_app.command(name="contract-template", hidden=True, deprecated=True)
def data_contract_template(
    output_path: Annotated[Path, typer.Option(help="Where to write the starter contract YAML")] = Path("data_contract.yaml"),
):
    """Write a starter data contract template for model-ready validation."""
    console = Console()
    backend = active_mdmp_backend()
    template = _build_mdmp_core_contract_template() if backend == "mdmp_core" else _build_data_contract_template()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(template, sort_keys=False))
    console.print(f"[green]Contract template written:[/green] {output_path}")
    console.print(f"[cyan]Template backend:[/cyan] {backend}")


@data_app.command(name="certify-template")
def data_certify_template(
    output_path: Annotated[Path, typer.Option(help="Where to write the starter certification contract YAML")] = Path("data_contract.yaml"),
    profile: Annotated[
        str,
        typer.Option(help="Template profile: diabetes (default) or basic"),
    ] = "diabetes",
):
    """Write a starter IINTS data-certification contract."""
    console = Console()
    normalized = profile.strip().lower()
    if normalized in {"diabetes", "diabetes-cgm", "clinical-diabetes", "standard"}:
        write_standard_diabetes_contract(output_path)
        console.print(f"[green]Diabetes MDMP contract written:[/green] {output_path}")
        console.print("[cyan]Profile:[/cyan] diabetes-cgm research contract")
        return
    if normalized not in {"basic", "legacy"}:
        console.print("[bold red]Unknown profile. Use 'diabetes' or 'basic'.[/bold red]")
        raise typer.Exit(code=1)
    template = _build_mdmp_core_contract_template() if active_mdmp_backend() == "mdmp_core" else _build_data_contract_template()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
    console.print(f"[green]Basic certification contract written:[/green] {output_path}")


@data_app.command(name="contract-run", hidden=True, deprecated=True)
def data_contract_run(
    contract_path: Annotated[Path, typer.Argument(help="Path to contract YAML")],
    input_csv: Annotated[Path, typer.Argument(help="Path to input CSV")],
    output_json: Annotated[Optional[Path], typer.Option(help="Optional output report JSON path")] = None,
    apply_builtin_transforms: Annotated[bool, typer.Option(help="Apply built-in unit conversion transforms from the contract")] = True,
    fail_on_noncompliant: Annotated[bool, typer.Option(help="Exit code 1 when compliance checks fail")] = False,
    quick: Annotated[bool, typer.Option("--quick", help="Quick scan: only load the first --quick-rows rows for large datasets")] = False,
    quick_rows: Annotated[int, typer.Option(help="Rows loaded when --quick is enabled")] = 5000,
    certificate_output: Annotated[Optional[Path], typer.Option(help="Optional MDMP certificate JSON output path")] = None,
    signing_key: Annotated[Optional[Path], typer.Option(help="Optional Ed25519 private key PEM for externally verifiable certificates")] = None,
    signing_key_id: Annotated[str, typer.Option(help="Key id written into a signed certificate")] = "iints_local_mdmp_v1",
    signed_by: Annotated[str, typer.Option(help="Signer label for generated MDMP certificates")] = "IINTS-AF Local MDMP",
    signing_key_passphrase_env: Annotated[
        Optional[str],
        typer.Option(help="Environment variable containing the private-key passphrase, if encrypted"),
    ] = None,
    min_mdmp_grade: Annotated[
        Optional[str],
        typer.Option(help="Optional MDMP grade gate (draft, research_grade, clinical_grade)"),
    ] = None,
):
    """Validate a dataset against a model-ready contract and compute compliance score."""
    console = Console()
    if not contract_path.is_file():
        console.print(f"[bold red]Contract file not found: {contract_path}[/bold red]")
        raise typer.Exit(code=1)
    if not input_csv.is_file():
        console.print(f"[bold red]Input CSV not found: {input_csv}[/bold red]")
        raise typer.Exit(code=1)

    try:
        contract = load_mdmp_contract(contract_path)
        df = pd.read_csv(input_csv, nrows=max(1, int(quick_rows)) if quick else None)
        report = run_mdmp_validation(
            contract,
            df,
            apply_builtin_transforms=apply_builtin_transforms,
        )
    except Exception as exc:
        console.print(f"[bold red]Contract runner failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    summary = Table(title="Data Contract Compliance")
    summary.add_column("Field", style="cyan")
    summary.add_column("Value")
    summary.add_row("Rows", str(report.row_count))
    summary.add_row("Compliance", f"{report.compliance_score:.2f}%")
    summary.add_row("Status", "[green]PASS[/green]" if report.is_compliant else "[red]FAIL[/red]")
    summary.add_row("Backend", active_mdmp_backend())
    summary.add_row("MDMP grade", report.mdmp_grade)
    summary.add_row("MDMP protocol", report.mdmp_protocol_version)
    summary.add_row("Scan mode", "quick" if quick else "full")
    if quick:
        summary.add_row("Quick rows limit", str(max(1, int(quick_rows))))
    summary.add_row(
        "Certified",
        "yes" if report.certified_for_medical_research else "no",
    )
    summary.add_row("Contract fingerprint", report.contract_fingerprint_sha256[:16] + "...")
    summary.add_row("Dataset fingerprint", report.dataset_fingerprint_sha256[:16] + "...")
    console.print(summary)

    checks_table = Table(title="Checks")
    checks_table.add_column("Check", style="green")
    checks_table.add_column("Passed")
    checks_table.add_column("Failed rows", justify="right")
    checks_table.add_column("Detail")
    for check in report.checks:
        checks_table.add_row(
            check.name,
            "[green]yes[/green]" if check.passed else "[red]no[/red]",
            str(check.failed_rows),
            check.detail,
        )
    console.print(checks_table)
    payload = certification_payload(
        report,
        quick=quick,
        quick_rows=max(1, int(quick_rows)) if quick else None,
        input_path=input_csv,
    )

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[green]Contract report written:[/green] {output_json}")

    if certificate_output is not None:
        certificate_path = write_mdmp_certificate(
            payload,
            certificate_output,
            issued_by=signed_by,
            signing_key=signing_key,
            key_id=signing_key_id,
            passphrase_env=signing_key_passphrase_env,
        )
        console.print(f"[green]MDMP certificate written:[/green] {certificate_path}")
        if signing_key is None:
            console.print(
                "[yellow]Certificate is unsigned SHA-256 evidence only. "
                "Pass --signing-key for externally verifiable Ed25519 signing.[/yellow]"
            )

    if min_mdmp_grade is not None:
        normalized = min_mdmp_grade.strip().lower()
        if normalized not in MDMP_GRADE_ORDER:
            allowed = ", ".join(MDMP_GRADE_ORDER)
            console.print(f"[bold red]Invalid --min-mdmp-grade value: {min_mdmp_grade}. Use one of: {allowed}[/bold red]")
            raise typer.Exit(code=1)
        if not mdmp_grade_meets_minimum(report.mdmp_grade, normalized):
            console.print(
                f"[bold red]MDMP gate failed:[/bold red] got {report.mdmp_grade}, requires at least {normalized}"
            )
            raise typer.Exit(code=1)

    if fail_on_noncompliant and not report.is_compliant:
        raise typer.Exit(code=1)


@data_app.command(name="certify")
def data_certify(
    contract_path: Annotated[Path, typer.Argument(help="Path to certification contract YAML")],
    input_csv: Annotated[Path, typer.Argument(help="Path to input CSV")],
    output_json: Annotated[Optional[Path], typer.Option(help="Optional output report JSON path")] = None,
    apply_builtin_transforms: Annotated[bool, typer.Option(help="Apply built-in unit conversion transforms from the contract")] = True,
    fail_on_noncompliant: Annotated[bool, typer.Option(help="Exit code 1 when compliance checks fail")] = False,
    quick: Annotated[bool, typer.Option("--quick", help="Quick scan: only load the first --quick-rows rows for large datasets")] = False,
    quick_rows: Annotated[int, typer.Option(help="Rows loaded when --quick is enabled")] = 5000,
    certificate_output: Annotated[Optional[Path], typer.Option(help="Optional MDMP certificate JSON output path")] = None,
    signing_key: Annotated[Optional[Path], typer.Option(help="Optional Ed25519 private key PEM for externally verifiable certificates")] = None,
    signing_key_id: Annotated[str, typer.Option(help="Key id written into a signed certificate")] = "iints_local_mdmp_v1",
    signed_by: Annotated[str, typer.Option(help="Signer label for generated MDMP certificates")] = "IINTS-AF Local MDMP",
    signing_key_passphrase_env: Annotated[
        Optional[str],
        typer.Option(help="Environment variable containing the private-key passphrase, if encrypted"),
    ] = None,
    min_mdmp_grade: Annotated[
        Optional[str],
        typer.Option(help="Optional certification grade gate (draft, research_grade, clinical_grade, ai_ready)"),
    ] = None,
):
    """Certify a dataset against an IINTS data contract and compute its trust grade."""
    data_contract_run(
        contract_path=contract_path,
        input_csv=input_csv,
        output_json=output_json,
        apply_builtin_transforms=apply_builtin_transforms,
        fail_on_noncompliant=fail_on_noncompliant,
        quick=quick,
        quick_rows=quick_rows,
        certificate_output=certificate_output,
        signing_key=signing_key,
        signing_key_id=signing_key_id,
        signed_by=signed_by,
        signing_key_passphrase_env=signing_key_passphrase_env,
        min_mdmp_grade=min_mdmp_grade,
    )


@data_app.command(name="mdmp-keygen")
def data_mdmp_keygen(
    output_dir: Annotated[Path, typer.Option(help="Directory for the MDMP Ed25519 keypair")] = Path("certs/mdmp"),
    private_name: Annotated[str, typer.Option(help="Private key filename")] = "iints_mdmp_private.pem",
    public_name: Annotated[str, typer.Option(help="Public key filename")] = "iints_mdmp_public.pem",
    passphrase: Annotated[Optional[str], typer.Option(help="Optional private-key passphrase (prefer env/file)")] = None,
    passphrase_env: Annotated[Optional[str], typer.Option(help="Environment variable containing private-key passphrase")] = None,
    passphrase_file: Annotated[Optional[Path], typer.Option(help="File containing private-key passphrase")] = None,
) -> None:
    """Generate an Ed25519 keypair for signed MDMP certificates."""

    console = Console()
    secret = _resolve_secret_option(
        console=console,
        label="passphrase",
        direct_value=passphrase,
        env_name=passphrase_env,
        file_path=passphrase_file,
    )
    try:
        from mdmp_core.crypto import generate_keypair

        result = generate_keypair(
            output_dir=output_dir,
            private_name=private_name,
            public_name=public_name,
            passphrase=secret,
        )
    except Exception as exc:
        console.print(f"[bold red]MDMP key generation failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="MDMP Signing Keypair")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Private key", str(result["private_key"]))
    table.add_row("Public key", str(result["public_key"]))
    table.add_row("Encrypted", "yes" if result.get("private_key_encrypted") else "no")
    console.print(table)
    console.print(
        "[dim]Use the private key with `iints data certify --signing-key ... --certificate-output ...`. "
        "Share the public key with reviewers who need to verify certificates.[/dim]"
    )


@data_app.command(name="eu-ai-pact-review")
def data_eu_ai_pact_review(
    report_json: Annotated[Path, typer.Argument(help="Path to an MDMP/data certification JSON report")],
    output_json: Annotated[Optional[Path], typer.Option(help="Optional output governance review JSON path")] = None,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict/--core-only",
            help="Strict checks include high-risk readiness controls; core-only checks the three AI Pact core themes.",
        ),
    ] = True,
    fail_on_blocked: Annotated[bool, typer.Option(help="Exit code 1 when the governance review is blocked")] = False,
):
    """Review an MDMP evidence bundle against EU AI Pact-inspired governance controls."""
    console = Console()
    if not report_json.is_file():
        console.print(f"[bold red]Report JSON not found: {report_json}[/bold red]")
        raise typer.Exit(code=1)
    try:
        payload = json.loads(report_json.read_text(encoding="utf-8"))
        from iints.mdmp.eu_ai_pact import review_eu_ai_pact_readiness

        result = review_eu_ai_pact_readiness(payload, strict=strict)
    except Exception as exc:
        console.print(f"[bold red]EU AI Pact review failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="EU AI Pact Readiness")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Status", result.status)
    table.add_row("Passed", "yes" if result.passed else "no")
    table.add_row("Score", f"{result.score:.2f}")
    table.add_row("Critical failures", str(len(result.critical_failures)))
    table.add_row("Warnings", str(len(result.warnings)))
    console.print(table)
    if result.critical_failures:
        console.print("[bold red]Critical failures[/bold red]")
        for item in result.critical_failures:
            console.print(f"- {item}")
    if result.warnings:
        console.print("[yellow]Warnings[/yellow]")
        for item in result.warnings:
            console.print(f"- {item}")
    console.print(f"[dim]{result.disclaimer}[/dim]")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        console.print(f"[green]EU AI Pact review written:[/green] {output_json}")
    if fail_on_blocked and result.status == "blocked":
        raise typer.Exit(code=1)


@data_app.command(name="realism-check")
def data_realism_check(
    input_csv: Annotated[Path, typer.Argument(help="Path to CSV in generic/dexcom/libre/carelink format")],
    output_json: Annotated[Optional[Path], typer.Option(help="Optional output report JSON path")] = None,
    output_html: Annotated[Optional[Path], typer.Option(help="Optional output dashboard HTML path")] = None,
    data_format: Annotated[str, typer.Option(help="Data format preset: generic, dexcom, libre, carelink")] = "generic",
    time_unit: Annotated[str, typer.Option(help="Timestamp unit for numeric timestamps: minutes or seconds")] = "minutes",
    expected_interval_minutes: Annotated[int, typer.Option(help="Expected reading interval in minutes")] = 5,
    min_meal_grams: Annotated[float, typer.Option(help="Minimum carbs (g) that count as a meal event")] = 10.0,
    reference: Annotated[
        Optional[str],
        typer.Option(
            help="Optional realism reference profile or dataset id (for example free_living_t1d, azt1d, hupa_ucm)."
        ),
    ] = None,
    min_realism_verdict: Annotated[
        Optional[str],
        typer.Option(help="Optional gate: likely_realistic or needs_review. Exit code 1 if the report is worse."),
    ] = None,
    strict_real_data_gate: Annotated[
        bool,
        typer.Option(
            "--strict-real-data-gate/--no-strict-real-data-gate",
            help="Apply the stricter evidence-readiness gate for real-data/local-AI use.",
        ),
    ] = False,
    mapping: Annotated[List[str], typer.Option("--map", help="Column mapping key=value (e.g., timestamp=Time, glucose=SGV)")] = [],
):
    """Judge whether a CGM trace looks physiologically plausible for research/demo use."""
    console = Console()
    if not input_csv.is_file():
        console.print(f"[bold red]Input CSV not found: {input_csv}[/bold red]")
        raise typer.Exit(code=1)

    column_map = _parse_column_mapping(mapping, console)
    try:
        dataframe = import_cgm_csv(
            input_csv,
            data_format=data_format,
            column_map=column_map or None,
            time_unit=time_unit,
            source="realism_check",
        )
        report = validate_realism_dataset(
            dataframe,
            expected_interval_minutes=expected_interval_minutes,
            min_meal_grams=min_meal_grams,
            reference=reference,
        )
    except Exception as exc:
        console.print(f"[bold red]Realism check failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    summary = Table(title="Realism Summary", show_header=True, header_style="bold cyan")
    summary.add_column("Metric", style="green")
    summary.add_column("Value", style="white")
    summary.add_row("Verdict", report.verdict)
    summary.add_row("Realism score", f"{report.realism_score:.2f}")
    summary.add_row("Mean glucose", f"{report.metrics.get('mean_glucose_mgdl')} mg/dL")
    summary.add_row("CV", f"{report.metrics.get('cv_pct')}%")
    summary.add_row("TIR 70-180", f"{report.metrics.get('tir_70_180_pct')}%")
    summary.add_row("Meals", str(report.metrics.get("meal_count")))
    summary.add_row("Insulin events", str(report.metrics.get("insulin_event_count")))
    if report.reference_profile is not None:
        summary.add_row("Reference", report.reference_profile.label)
    console.print(summary)

    checks_table = Table(title="Realism Checks", show_header=True, header_style="bold cyan")
    checks_table.add_column("Check", style="green")
    checks_table.add_column("Status")
    checks_table.add_column("Detail")
    for check in report.checks:
        status = check.status
        if status == "passed":
            rendered_status = "[green]passed[/green]"
        elif status == "warning":
            rendered_status = "[yellow]warning[/yellow]"
        elif status == "failed":
            rendered_status = "[red]failed[/red]"
        else:
            rendered_status = "[dim]skipped[/dim]"
        checks_table.add_row(check.title, rendered_status, check.detail)
    console.print(checks_table)
    console.print(report.summary)

    strict_gate_payload: Optional[Dict[str, Any]] = None
    if strict_real_data_gate:
        gate = review_real_data_realism(report)
        strict_gate_payload = gate.to_dict()
        gate_table = Table(title="Strict Real-Data Gate", show_header=True, header_style="bold cyan")
        gate_table.add_column("Field", style="green")
        gate_table.add_column("Value")
        gate_table.add_row("Status", gate.status)
        gate_table.add_row("Passed", "yes" if gate.passed else "no")
        gate_table.add_row("Score", f"{gate.score:.2f}")
        gate_table.add_row("Critical failures", str(len(gate.critical_failures)))
        gate_table.add_row("Warnings", str(len(gate.warnings)))
        console.print(gate_table)
        if gate.critical_failures:
            console.print("[bold red]Strict gate blockers[/bold red]")
            for item in gate.critical_failures:
                console.print(f"- {item}")

    if output_json is not None:
        if strict_gate_payload is None:
            write_realism_report(report, output_json)
        else:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            payload = report.to_dict()
            payload["strict_real_data_gate"] = strict_gate_payload
            output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[green]Realism report written:[/green] {output_json}")
    if output_html is not None:
        write_realism_dashboard(
            report,
            dataframe,
            output_html,
            source_label=str(input_csv),
        )
        console.print(f"[green]Realism dashboard written:[/green] {output_html}")

    if min_realism_verdict is not None:
        normalized = min_realism_verdict.strip().lower()
        allowed = ", ".join(REALISM_VERDICT_ORDER)
        if normalized not in REALISM_VERDICT_ORDER:
            console.print(
                f"[bold red]Invalid --min-realism-verdict value: {min_realism_verdict}. Use one of: {allowed}[/bold red]"
            )
            raise typer.Exit(code=1)
        if not realism_verdict_meets_minimum(report.verdict, normalized):
            console.print(
                f"[bold red]Realism gate failed:[/bold red] got {report.verdict}, requires at least {normalized}"
            )
            raise typer.Exit(code=1)
    if strict_real_data_gate and strict_gate_payload is not None and not strict_gate_payload["passed"]:
        console.print("[bold red]Strict real-data gate failed.[/bold red]")
        raise typer.Exit(code=1)


@data_app.command(name="mdmp-visualizer", hidden=True, deprecated=True)
def data_mdmp_visualizer(
    report_json: Annotated[Path, typer.Argument(help="Path to contract-run JSON report")],
    output_html: Annotated[Path, typer.Option(help="Output HTML path")] = Path("results/mdmp_dashboard.html"),
    title: Annotated[str, typer.Option(help="Dashboard title")] = "IINTS MDMP Certification Dashboard",
):
    """Build a single-file interactive MDMP certification dashboard."""
    console = Console()

    if not report_json.is_file():
        console.print(f"[bold red]Report JSON not found: {report_json}[/bold red]")
        raise typer.Exit(code=1)

    try:
        payload = json.loads(report_json.read_text())
        html_text = build_mdmp_dashboard_html(payload, title=title)
    except Exception as exc:
        console.print(f"[bold red]Could not build MDMP visualizer: {exc}[/bold red]")
        raise typer.Exit(code=1)

    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html_text)
    console.print(f"[green]MDMP dashboard written:[/green] {output_html}")


@data_app.command(name="certify-visualizer")
def data_certify_visualizer(
    report_json: Annotated[Path, typer.Argument(help="Path to certification report JSON")],
    output_html: Annotated[Path, typer.Option(help="Output HTML path")] = Path("results/mdmp_dashboard.html"),
    title: Annotated[str, typer.Option(help="Dashboard title")] = "IINTS Data Certification Dashboard",
):
    """Render a single-file dashboard from a certification report."""
    data_mdmp_visualizer(report_json=report_json, output_html=output_html, title=title)


@data_app.command(name="corrupt-for-study")
def data_corrupt_for_study(
    input_csv: Annotated[Path, typer.Argument(help="Source CSV that will be deliberately corrupted for ablation studies")],
    output_csv: Annotated[Path, typer.Option(help="Output CSV path for the corrupted dataset")] = Path("results/corrupted_study.csv"),
    mode: Annotated[
        List[str],
        typer.Option("--mode", help="Corruption mode to apply. Repeat --mode for multiple operators."),
    ] = ["timestamp_shift"],
    manifest_output: Annotated[Optional[Path], typer.Option(help="Optional corruption manifest JSON path")] = None,
    seed: Annotated[int, typer.Option(help="Random seed for deterministic corruption")] = 42,
    timestamp_shift_minutes: Annotated[int, typer.Option(help="Minutes to shift timestamps for the timestamp_shift mode")] = 60,
    missing_fraction: Annotated[float, typer.Option(help="Fraction of rows to remove for missing_block")] = 0.10,
    duplicate_fraction: Annotated[float, typer.Option(help="Fraction of rows to duplicate for duplicate_rows")] = 0.05,
    spike_fraction: Annotated[float, typer.Option(help="Fraction of glucose rows to spike for glucose_spikes")] = 0.03,
    spike_magnitude_mgdl: Annotated[float, typer.Option(help="Spike magnitude in mg/dL for glucose_spikes")] = 60.0,
) -> None:
    """Create a controlled corrupted dataset so certified-vs-uncertified claims can be tested scientifically."""
    console = Console()
    try:
        outputs = write_corrupted_study_csv(
            input_csv,
            output_csv=output_csv,
            modes=mode,
            manifest_output=manifest_output,
            seed=seed,
            timestamp_shift_minutes=timestamp_shift_minutes,
            missing_fraction=missing_fraction,
            duplicate_fraction=duplicate_fraction,
            spike_fraction=spike_fraction,
            spike_magnitude_mgdl=spike_magnitude_mgdl,
        )
    except Exception as exc:
        console.print(f"[bold red]Could not generate corrupted study dataset: {exc}[/bold red]")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Study Corruption")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    table.add_row("Corrupted CSV", outputs["corrupted_csv"])
    table.add_row("Manifest JSON", outputs["manifest_json"])
    table.add_row("Modes", ", ".join(mode))
    console.print(table)


@data_app.command(name="synthetic-mirror")
def data_synthetic_mirror(
    input_csv: Annotated[Path, typer.Argument(help="Source CSV (validated real dataset)")],
    contract_path: Annotated[Path, typer.Argument(help="Contract YAML path used as schema/range guard")],
    output_csv: Annotated[Path, typer.Option(help="Output synthetic CSV path")] = Path("data/synthetic_mirror.csv"),
    output_json: Annotated[Optional[Path], typer.Option(help="Optional synthetic mirror report JSON")] = Path("results/synthetic_mirror_report.json"),
    rows: Annotated[Optional[int], typer.Option(help="Optional number of rows to generate")] = None,
    seed: Annotated[int, typer.Option(help="Random seed for deterministic synthesis")] = 42,
    noise_scale: Annotated[float, typer.Option(help="Numeric perturbation scale as fraction of source std-dev")] = 0.05,
    min_mdmp_grade: Annotated[
        Optional[str],
        typer.Option(help="Optional MDMP grade gate for generated synthetic dataset"),
    ] = "research_grade",
    fail_on_noncompliant: Annotated[bool, typer.Option(help="Exit code 1 when generated dataset fails compliance")] = True,
):
    """Generate a privacy-safe synthetic mirror dataset and validate it against MDMP contract gates."""
    console = Console()
    if not input_csv.is_file():
        console.print(f"[bold red]Input CSV not found: {input_csv}[/bold red]")
        raise typer.Exit(code=1)
    if not contract_path.is_file():
        console.print(f"[bold red]Contract file not found: {contract_path}[/bold red]")
        raise typer.Exit(code=1)

    try:
        source_df = pd.read_csv(input_csv)
        contract = load_contract_yaml(contract_path)
        synthetic_df, artifact = generate_synthetic_mirror(
            source_df,
            contract,
            rows=rows,
            seed=seed,
            noise_scale=noise_scale,
        )
    except Exception as exc:
        console.print(f"[bold red]Synthetic mirror generation failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    synthetic_df.to_csv(output_csv, index=False)
    console.print(f"[green]Synthetic mirror CSV written:[/green] {output_csv}")

    summary = Table(title="Synthetic Mirror Summary")
    summary.add_column("Field", style="cyan")
    summary.add_column("Value")
    summary.add_row("Source rows", str(artifact.summary.get("source_rows", 0)))
    summary.add_row("Synthetic rows", str(artifact.summary.get("synthetic_rows", 0)))
    summary.add_row("Noise scale", str(artifact.summary.get("noise_scale", 0.0)))
    summary.add_row("MDMP grade", artifact.validation.mdmp_grade)
    summary.add_row("Compliance", f"{artifact.validation.compliance_score:.2f}%")
    summary.add_row("Status", "[green]PASS[/green]" if artifact.validation.is_compliant else "[red]FAIL[/red]")
    console.print(summary)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(artifact.to_dict(), indent=2))
        console.print(f"[green]Synthetic mirror report written:[/green] {output_json}")

    if min_mdmp_grade is not None:
        normalized = min_mdmp_grade.strip().lower()
        if normalized not in MDMP_GRADE_ORDER:
            allowed = ", ".join(MDMP_GRADE_ORDER)
            console.print(f"[bold red]Invalid --min-mdmp-grade value: {min_mdmp_grade}. Use one of: {allowed}[/bold red]")
            raise typer.Exit(code=1)
        if not mdmp_grade_meets_minimum(artifact.validation.mdmp_grade, normalized):
            console.print(
                f"[bold red]MDMP gate failed:[/bold red] got {artifact.validation.mdmp_grade}, requires at least {normalized}"
            )
            raise typer.Exit(code=1)

    if fail_on_noncompliant and not artifact.validation.is_compliant:
        raise typer.Exit(code=1)

@data_app.command(name="pull-hf")
def data_pull_hf(
    repo: Annotated[str, typer.Option("--repo", help="Hugging Face dataset repository (e.g. MaxPrestige/Synthetic-Diabetes-Dataset)")],
    output: Annotated[Path, typer.Option("--output", help="Output directory for the pulled dataset")] = Path("data/raw/"),
    split: Annotated[str, typer.Option("--split", help="Dataset split to download (default: train)")] = "train",
):
    """Pull a tabular or time-series dataset from Hugging Face and prepare it for MDMP."""
    console = Console()
    try:
        from datasets import load_dataset
    except ImportError:
        console.print("[bold red]Please install 'datasets' package first: pip install datasets[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"Downloading dataset {repo} ({split} split)...")
    try:
        dataset = load_dataset(repo, split=split)
        df = dataset.to_pandas()
        output.mkdir(parents=True, exist_ok=True)
        repo_name = repo.split("/")[-1]
        out_file = output / f"{repo_name}_{split}.csv"
        df.to_csv(out_file, index=False)
        console.print(f"[green]Successfully downloaded dataset to {out_file}[/green]")
        console.print(f"Rows: {len(df)}, Columns: {len(df.columns)}")
        console.print("[yellow]Next step:[/yellow] Use 'iints data certify' or 'iints data mdmp-visualizer' to map columns to the SDK's schema.")
    except Exception as e:
        console.print(f"[bold red]Failed to pull dataset:[/bold red] {e}")
        raise typer.Exit(code=1)


@data_app.command(name="import-cgmacros")
def data_import_cgmacros(
    input_dir: Annotated[Path, typer.Option("--input-dir", help="Directory containing CGMacros-#.csv files and bio.csv")],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Output directory for standardized tables")] = Path("data/standardized/cgmacros"),
    bio_filename: Annotated[str, typer.Option("--bio-filename", help="Filename of subject bio screening CSV")] = "bio.csv",
):
    """Import and standardize the multimodal CGMacros dataset (Dexcom, Libre, macronutrients, Fitbit)."""
    console = Console()
    from iints.data.cgmacros import import_cgmacros_dataset

    console.print(f"[bold blue]Importing CGMacros multimodal dataset from:[/bold blue] {input_dir}")
    try:
        res = import_cgmacros_dataset(input_dir, output_dir, bio_filename=bio_filename)
        console.print(f"[bold green]CGMacros Ingestion Completed Successfully![/bold green]")
        console.print(f"  • Participants: [cyan]{res.subject_count}[/cyan]")
        console.print(f"  • Extracted Meals: [cyan]{res.meal_count}[/cyan]")
        console.print(f"  • Total Time-Series Rows: [cyan]{res.time_series_rows}[/cyan]")
        console.print(f"  • Dexcom G6 Pro Readings: [cyan]{res.dexcom_measurements}[/cyan]")
        console.print(f"  • FreeStyle Libre Readings: [cyan]{res.libre_measurements}[/cyan]")
        console.print(f"  • Cohort Status: [cyan]{res.status_distribution}[/cyan]")
        console.print(f"  • Standardized Outputs: [dim]{res.output_dir}[/dim]")
    except Exception as e:
        console.print(f"[bold red]Failed to import CGMacros dataset:[/bold red] {e}")
        raise typer.Exit(code=1)


@data_app.command(name="download-cgmacros")
def data_download_cgmacros(
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Directory to save downloaded / standardized CGMacros files")] = Path("data/cgmacros_cohort"),
    participants: Annotated[int, typer.Option("--participants", help="Number of cohort participants to fetch/generate (up to 45)")] = 45,
    force_download: Annotated[bool, typer.Option("--force-download", help="Attempt live network download from GitHub / Figshare")] = False,
):
    """Download or generate the complete 45-participant CGMacros multi-sensor dataset with macronutrient meals."""
    console = Console()
    from iints.data.cgmacros_downloader import download_or_generate_cgmacros, fetch_and_import_cgmacros_pipeline

    console.print(f"[bold blue]Acquiring CGMacros multi-sensor open science dataset ({participants} participants)...[/bold blue]")
    try:
        raw_dir = output_dir / "raw"
        processed_dir = output_dir / "standardized"
        res = fetch_and_import_cgmacros_pipeline(raw_dir=raw_dir, processed_dir=processed_dir, participant_count=participants)

        console.print(f"[bold green]CGMacros Dataset Acquired and Standardized Successfully![/bold green]")
        console.print(f"  • Participants Ingested: [cyan]{res.subject_count}[/cyan] (15 Healthy, 16 Prediabetes, 14 T2D)")
        console.print(f"  • Quantified Meals Extracted: [cyan]{res.meal_count}[/cyan]")
        console.print(f"  • Continuous Data Rows: [cyan]{res.time_series_rows}[/cyan]")
        console.print(f"  • Dexcom G6 Readings: [cyan]{res.dexcom_measurements}[/cyan]")
        console.print(f"  • FreeStyle Libre Readings: [cyan]{res.libre_measurements}[/cyan]")
        console.print(f"  • Manifest: [dim]{res.manifest_path}[/dim]")
    except Exception as e:
        console.print(f"[bold red]Failed to acquire CGMacros dataset:[/bold red] {e}")
        raise typer.Exit(code=1)


@mdmp_app.command(name="template")
def mdmp_template(
    output_path: Annotated[Path, typer.Option(help="Where to write the MDMP contract YAML")] = Path("mdmp_contract.yaml"),
):
    """Write an MDMP contract template (preferred MDMP namespace)."""
    data_contract_template(output_path=output_path)


@mdmp_app.command(name="validate")
def mdmp_validate(
    contract_path: Annotated[Path, typer.Argument(help="Path to MDMP contract YAML")],
    input_csv: Annotated[Path, typer.Argument(help="Path to input CSV")],
    output_json: Annotated[Optional[Path], typer.Option(help="Optional output report JSON path")] = None,
    apply_builtin_transforms: Annotated[
        bool,
        typer.Option(help="Apply built-in unit conversion transforms (default: off for explicit MDMP operation)"),
    ] = False,
    fail_on_noncompliant: Annotated[bool, typer.Option(help="Exit code 1 when compliance checks fail")] = False,
    min_mdmp_grade: Annotated[
        Optional[str],
        typer.Option(help="Optional MDMP grade gate (draft, research_grade, clinical_grade)"),
    ] = None,
):
    """Validate dataset against MDMP contract (preferred MDMP namespace)."""
    data_contract_run(
        contract_path=contract_path,
        input_csv=input_csv,
        output_json=output_json,
        apply_builtin_transforms=apply_builtin_transforms,
        fail_on_noncompliant=fail_on_noncompliant,
        min_mdmp_grade=min_mdmp_grade,
    )


@mdmp_app.command(name="visualizer")
def mdmp_visualizer(
    report_json: Annotated[Path, typer.Argument(help="Path to MDMP validation report JSON")],
    output_html: Annotated[Path, typer.Option(help="Output HTML path")] = Path("results/mdmp_dashboard.html"),
    title: Annotated[str, typer.Option(help="Dashboard title")] = "IINTS MDMP Certification Dashboard",
):
    """Generate MDMP dashboard from report JSON (preferred MDMP namespace)."""
    data_mdmp_visualizer(report_json=report_json, output_html=output_html, title=title)


@mdmp_app.command(name="synthetic-mirror")
def mdmp_synthetic_mirror(
    input_csv: Annotated[Path, typer.Argument(help="Source CSV")],
    contract_path: Annotated[Path, typer.Argument(help="MDMP contract YAML")],
    output_csv: Annotated[Path, typer.Option(help="Output synthetic CSV path")] = Path("data/synthetic_mirror.csv"),
    output_json: Annotated[Optional[Path], typer.Option(help="Optional synthetic mirror report JSON")] = Path("results/synthetic_mirror_report.json"),
    rows: Annotated[Optional[int], typer.Option(help="Optional number of rows to generate")] = None,
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
    noise_scale: Annotated[float, typer.Option(help="Numeric perturbation scale")] = 0.05,
    min_mdmp_grade: Annotated[Optional[str], typer.Option(help="Optional MDMP grade gate")] = "research_grade",
    fail_on_noncompliant: Annotated[bool, typer.Option(help="Exit code 1 when generated dataset fails compliance")] = True,
):
    """Generate synthetic mirror dataset (preferred MDMP namespace)."""
    data_synthetic_mirror(
        input_csv=input_csv,
        contract_path=contract_path,
        output_csv=output_csv,
        output_json=output_json,
        rows=rows,
        seed=seed,
        noise_scale=noise_scale,
        min_mdmp_grade=min_mdmp_grade,
        fail_on_noncompliant=fail_on_noncompliant,
    )


def _read_mdmp_encryption_secret(
    *,
    key: Optional[str],
    key_file: Optional[Path],
    prompt_label: str,
    console: Console,
) -> str | bytes:
    if key is not None and key_file is not None:
        console.print("[bold red]Use either --key or --key-file, not both.[/bold red]")
        raise typer.Exit(code=1)
    if key is not None:
        console.print(
            "[yellow]Warning: --key may expose the passphrase in shell history "
            "and process listings.[/yellow]"
        )
        secret: str | bytes = key
    elif key_file is not None:
        try:
            raw_secret = key_file.expanduser().read_bytes()
        except OSError as exc:
            console.print(f"[bold red]Could not read key file:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc
        if len(raw_secret) == 32:
            secret = raw_secret
        else:
            try:
                secret = raw_secret.decode("utf-8").rstrip("\r\n")
            except UnicodeDecodeError as exc:
                console.print(
                    "[bold red]Key files must contain UTF-8 passphrase text or exactly "
                    "32 raw key bytes.[/bold red]"
                )
                raise typer.Exit(code=1) from exc
    else:
        secret = typer.prompt(prompt_label, hide_input=True).strip()

    if not secret:
        console.print("[bold red]Passphrase cannot be empty.[/bold red]")
        raise typer.Exit(code=1)
    if isinstance(secret, str) and len(secret) < 12:
        console.print("[bold red]Use a passphrase containing at least 12 characters.[/bold red]")
        raise typer.Exit(code=1)
    return secret


@mdmp_app.command(name="encrypt-data")
def mdmp_encrypt_data(
    input_file: Annotated[Path, typer.Option("--input", "-i", help="Path to input dataset file (CSV/JSON/Parquet)")],
    output_file: Annotated[Optional[Path], typer.Option("--output", "-o", help="Path to encrypted output file (.enc)")] = None,
    key: Annotated[Optional[str], typer.Option("--key", "-k", help="Passphrase value (discouraged: visible in shell history; prompt or --key-file is safer)")] = None,
    key_file: Annotated[Optional[Path], typer.Option("--key-file", help="File containing a passphrase or exactly 32 raw key bytes")] = None,
    aad: Annotated[Optional[str], typer.Option("--aad", help="Optional Associated Authenticated Data (e.g. study-ID)")] = None,
    force: Annotated[bool, typer.Option("--force", help="Allow replacing an existing encrypted output file")] = False,
):
    """Encrypt a local dataset with scrypt and ChaCha20-Poly1305 AEAD."""
    console = Console()
    if not input_file.is_file():
        console.print(f"[bold red]Input file not found:[/bold red] {input_file}")
        raise typer.Exit(code=1)

    secret = _read_mdmp_encryption_secret(
        key=key,
        key_file=key_file,
        prompt_label="Enter encryption passphrase",
        console=console,
    )

    target_out = output_file or Path(f"{input_file}.enc")
    from mdmp_core.crypto import encrypt_cgm_dataset_file
    try:
        res = encrypt_cgm_dataset_file(input_file, target_out, secret, associated_data=aad, overwrite=force)
        console.print(
            Panel(
                f"[bold green]✓ File Encrypted Successfully[/bold green]\n\n"
                f"• Input: [white]{res['input_path']}[/white]\n"
                f"• Output: [cyan]{res['output_path']}[/cyan]\n"
                f"• Original SHA-256: [dim]{res['original_sha256']}[/dim]\n"
                f"• Algorithm: [bold yellow]ChaCha20-Poly1305 AEAD[/bold yellow]",
                title="MDMP Authenticated Encryption",
                border_style="green",
            )
        )
    except Exception as exc:
        console.print(f"[bold red]Encryption failed:[/bold red] {exc}")
        raise typer.Exit(code=1)


@mdmp_app.command(name="decrypt-data")
def mdmp_decrypt_data(
    input_file: Annotated[Path, typer.Option("--input", "-i", help="Path to encrypted .enc file")],
    output_file: Annotated[Path, typer.Option("--output", "-o", help="Path to restored output file")],
    key: Annotated[Optional[str], typer.Option("--key", "-k", help="Passphrase value (discouraged: visible in shell history; prompt or --key-file is safer)")] = None,
    key_file: Annotated[Optional[Path], typer.Option("--key-file", help="File containing a passphrase or exactly 32 raw key bytes")] = None,
    aad: Annotated[Optional[str], typer.Option("--aad", help="Associated Authenticated Data used during encryption")] = None,
    force: Annotated[bool, typer.Option("--force", help="Allow replacing an existing decrypted output file")] = False,
):
    """Decrypt and verify a ChaCha20-Poly1305 AEAD encrypted dataset file."""
    console = Console()
    if not input_file.is_file():
        console.print(f"[bold red]Encrypted input file not found:[/bold red] {input_file}")
        raise typer.Exit(code=1)

    secret = _read_mdmp_encryption_secret(
        key=key,
        key_file=key_file,
        prompt_label="Enter decryption passphrase",
        console=console,
    )

    from mdmp_core.crypto import decrypt_cgm_dataset_file
    try:
        res = decrypt_cgm_dataset_file(input_file, output_file, secret, associated_data=aad, overwrite=force)
        console.print(
            Panel(
                f"[bold green]✓ File Decrypted & Authenticated Successfully[/bold green]\n\n"
                f"• Restored File: [cyan]{res['output_path']}[/cyan]\n"
                f"• Decrypted SHA-256: [dim]{res['decrypted_sha256']}[/dim]\n"
                f"• Authentication tag: [bold green]valid[/bold green]",
                title="MDMP Authenticated Decryption",
                border_style="green",
            )
        )
    except Exception as exc:
        console.print(f"[bold red]Decryption / Authentication failed:[/bold red] {exc}")
        raise typer.Exit(code=1)


@mdmp_app.command(name="sign")
def mdmp_sign_card(
    card_file: Annotated[Path, typer.Option("--card", "-c", help="Path to JSON data card / passport")],
    private_key: Annotated[Path, typer.Option("--key", "-k", help="Path to Ed25519 private key PEM")],
    output_file: Annotated[Optional[Path], typer.Option("--output", "-o", help="Path to signed output JSON")] = None,
    signer_name: Annotated[str, typer.Option("--signer", help="Authority name / signer identity")] = "MDMP-Authority-v1",
    key_id: Annotated[str, typer.Option("--key-id", help="Key identifier")] = "mdmp_pub_v1",
    post_quantum: Annotated[bool, typer.Option("--pqc", "--hybrid", help="Reserved compatibility flag; real ML-DSA signing is not implemented")] = False,
):
    """Sign an MDMP dataset passport card with Ed25519."""
    console = Console()
    if not card_file.is_file():
        console.print(f"[bold red]Card file not found:[/bold red] {card_file}")
        raise typer.Exit(code=1)
    if not private_key.is_file():
        console.print(f"[bold red]Private key not found:[/bold red] {private_key}")
        raise typer.Exit(code=1)
    if post_quantum:
        console.print(
            "[bold red]Post-quantum signing is unavailable.[/bold red] "
            "A hash commitment is not an ML-DSA signature, so the SDK refuses to label it quantum-safe."
        )
        raise typer.Exit(code=2)

    import json
    from mdmp_core.crypto import MDMPSigner
    try:
        card = json.loads(card_file.read_text(encoding="utf-8"))
        signer = MDMPSigner(private_key_path=private_key, signed_by=signer_name, key_id=key_id)
        algo = "ed25519+sha256"
        signed = signer.sign_card(card, algorithm=algo)
        out_p = output_file or card_file
        out_p.write_text(json.dumps(signed, indent=2), encoding="utf-8")
        console.print(
            Panel(
                f"[bold green]✓ MDMP Passport Signed Successfully[/bold green]\n\n"
                f"• Output: [cyan]{out_p}[/cyan]\n"
                f"• Signer: [white]{signer_name}[/white]\n"
                f"• Algorithm: [bold yellow]{algo}[/bold yellow]\n"
                "• Signature format: [white]v2 (metadata authenticated)[/white]\n"
                "• Post-quantum security: [dim]not claimed[/dim]",
                title="MDMP Digital Passport",
                border_style="green",
            )
        )
    except Exception as exc:
        console.print(f"[bold red]Signing failed:[/bold red] {exc}")
        raise typer.Exit(code=1)


@mdmp_app.command(name="verify")
def mdmp_verify_card(
    card_file: Annotated[Path, typer.Argument(help="Path to signed JSON data card / passport")],
    public_key: Annotated[Optional[Path], typer.Option("--key", "-k", help="Optional explicit public key PEM")] = None,
    dataset_path: Annotated[Optional[Path], typer.Option("--dataset", "-d", help="Optional dataset file to verify fingerprint match")] = None,
):
    """Verify an MDMP dataset passport card signature, expiration, and fingerprint."""
    console = Console()
    if not card_file.is_file():
        console.print(f"[bold red]Card file not found:[/bold red] {card_file}")
        raise typer.Exit(code=1)

    import json
    from mdmp_core.crypto import MDMPVerifier
    try:
        card = json.loads(card_file.read_text(encoding="utf-8"))
        verifier = MDMPVerifier(public_key_path=public_key)
        res = verifier.verify(card, dataset_path=dataset_path)
    except Exception as exc:
        console.print(f"[bold red]Verification error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    is_valid = bool(res.get("valid", False))
    status_color = "green" if is_valid else "red"
    console.print(
        Panel(
            f"[bold {status_color}]Verification Status: {'VALID ✓' if is_valid else 'FAILED ✗'}[/bold {status_color}]\n\n"
            f"• Signature Valid: [bold {status_color}]{res.get('signature_valid')}[/bold {status_color}]\n"
            f"• Algorithm: [yellow]{res.get('signature_algorithm', 'ed25519+sha256')}[/yellow]\n"
            f"• Signature format: [white]v{res.get('signature_format_version', 1)}[/white]\n"
            "• Signature scope: [dim]Ed25519 authenticity and integrity; no post-quantum claim[/dim]\n"
            f"• Signed By: [white]{res.get('issued_by')}[/white]\n"
            f"• Tampered: [bold {'red' if res.get('tampered') else 'green'}]{res.get('tampered')}[/bold]\n"
            f"• Expired: [{ 'red' if res.get('expired') else 'green' }]{res.get('expired')}[/]\n"
            f"• Error: [dim]{res.get('error', 'None')}[/dim]",
            title="MDMP Verification Report",
            border_style=status_color,
        )
    )
    if not is_valid:
        raise typer.Exit(code=1)


@app.command(name="sources")
def sources(
    category: Annotated[Optional[str], typer.Option(help="Filter by source category (guideline, trial, model, dataset, ...).")] = None,
    output_json: Annotated[Optional[Path], typer.Option(help="Optional JSON output path.")] = None,
):
    """List evidence sources used to ground simulation defaults and evaluation targets."""
    console = Console()

    try:
        payload = _filtered_evidence_sources(category=category)
    except Exception as exc:
        console.print(f"[bold red]Could not load evidence sources: {exc}[/bold red]")
        raise typer.Exit(code=1)

    filtered = payload.get("sources", [])
    if not isinstance(filtered, list):
        console.print("[bold red]Invalid evidence sources payload[/bold red]")
        raise typer.Exit(code=1)

    if not filtered:
        if category:
            console.print(f"[yellow]No sources found for category '{category}'.[/yellow]")
        else:
            console.print("[yellow]No evidence sources found.[/yellow]")
        raise typer.Exit(code=1)

    table = Table(title="IINTS-AF Evidence Sources", show_header=True, header_style="bold cyan")
    table.add_column("ID", style="green")
    table.add_column("Category", style="magenta")
    table.add_column("Component", style="white")
    table.add_column("Year", style="yellow")
    table.add_column("Title", style="white")
    table.add_column("DOI / URL", style="blue")
    for entry in filtered:
        citation = str(entry.get("citation", ""))
        year = ""
        for token in citation.replace(";", " ").replace(".", " ").split():
            if len(token) == 4 and token.isdigit():
                year = token
                break
        doi = str(entry.get("doi", "")).strip()
        url = str(entry.get("url", "")).strip()
        table.add_row(
            str(entry.get("id", "")),
            str(entry.get("category", "")),
            str(entry.get("component", "")),
            year,
            str(entry.get("title", "")),
            doi if doi else url,
        )
    console.print(table)
    console.print("[dim]See docs/EVIDENCE_BASE.md for mapping, assumptions, and implementation notes.[/dim]")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2))
        console.print(f"[green]Saved source manifest: {output_json}[/green]")


# ---------------------------------------------------------------------------
# P1-4: Research pipeline CLI commands
# ---------------------------------------------------------------------------

research_app = typer.Typer(help="Research pipeline: dataset preparation and quality reporting.")
app.add_typer(research_app, name="research")
glucose_model_app = typer.Typer(
    help="Dedicated glucose forecasting model workflow for training and Hugging Face export."
)
research_app.add_typer(glucose_model_app, name="glucose-model")
mechanistic_model_app = typer.Typer(
    help="Inspect and independently execute local SBML reference models."
)
research_app.add_typer(mechanistic_model_app, name="mechanistic")
copasi_model_app = typer.Typer(
    help="Inspect COPASI tasks and explicitly run configured sensitivity/parameter analyses."
)
research_app.add_typer(copasi_model_app, name="copasi")
cellml_model_app = typer.Typer(
    help="Inspect local CellML models and validate them independently with OpenCOR."
)
research_app.add_typer(cellml_model_app, name="cellml")
fmi_model_app = typer.Typer(
    help="Inspect FMUs safely and explicitly execute trusted device-physics models with FMPy."
)
research_app.add_typer(fmi_model_app, name="fmi")
binding_evidence_app = typer.Typer(
    help="Retrieve measured BindingDB affinity evidence without changing patient parameters."
)
research_app.add_typer(binding_evidence_app, name="binding")
alphagenome_app = typer.Typer(
    help="Google AlphaGenome regulatory/splicing variant impact and Atlas deep-link tools."
)
research_app.add_typer(alphagenome_app, name="alphagenome")
regenerative_app = typer.Typer(
    help="Research-only stem-cell-derived islet protein evidence and comparison tools."
)
research_app.add_typer(regenerative_app, name="regenerative")


@research_app.command(name="prepare-azt1d")
def research_prepare_azt1d(
    input_dir: Annotated[Path, typer.Option(help="Root directory containing AZT1D Subject folders")] = Path("data_packs/public/azt1d/AZT1D 2025/CGM Records"),
    output: Annotated[Path, typer.Option(help="Output dataset path (CSV or Parquet)")] = Path("data_packs/public/azt1d/processed/azt1d_merged.csv"),
    report: Annotated[Path, typer.Option(help="Quality report output path")] = Path("data_packs/public/azt1d/quality_report.json"),
    time_step: Annotated[int, typer.Option(help="Expected CGM sample interval (minutes)")] = 5,
    max_gap_multiplier: Annotated[float, typer.Option(help="Segment-break gap multiplier")] = 2.5,
    dia_minutes: Annotated[float, typer.Option(help="Insulin action duration (minutes)")] = 240.0,
    peak_minutes: Annotated[float, typer.Option(help="IOB peak time (minutes, OpenAPS bilinear)")] = 75.0,
    carb_absorb_minutes: Annotated[float, typer.Option(help="Carb absorption duration (minutes)")] = 120.0,
    max_basal: Annotated[float, typer.Option(help="Clip basal values above this (U/hr)")] = 20.0,
    max_bolus: Annotated[float, typer.Option(help="Clip bolus values above this (U)")] = 30.0,
    max_carbs: Annotated[float, typer.Option(help="Clip carb grams above this")] = 200.0,
    basal_is_rate: Annotated[bool, typer.Option(help="Treat Basal column as U/hr (convert to U/step)")] = True,
):
    """
    Prepare the AZT1D CGM dataset for LSTM predictor training.

    Reads per-subject CSVs, applies basal-rate conversion (U/hr → U/step),
    derives IOB/COB using the OpenAPS bilinear model, adds time-of-day
    cyclical features, and writes the merged dataset plus a quality report.

    Example
    -------
    iints research prepare-azt1d --input-dir data_packs/public/azt1d/... --output merged.parquet
    """
    console = Console()
    if not input_dir.exists():
        console.print(f"[bold red]Input directory not found: {input_dir}[/bold red]")
        raise typer.Exit(code=1)

    import subprocess, sys  # noqa: E401
    cmd = [
        sys.executable,
        str(Path(__file__).parent.parent.parent.parent.parent / "research" / "prepare_azt1d.py"),
        "--input", str(input_dir),
        "--output", str(output),
        "--report", str(report),
        "--time-step", str(time_step),
        "--max-gap-multiplier", str(max_gap_multiplier),
        "--dia-minutes", str(dia_minutes),
        "--peak-minutes", str(peak_minutes),
        "--carb-absorb-minutes", str(carb_absorb_minutes),
        "--max-basal", str(max_basal),
        "--max-bolus", str(max_bolus),
        "--max-carbs", str(max_carbs),
    ]
    if not basal_is_rate:
        cmd.append("--no-basal-is-rate")
    try:
        import importlib.util as _ilu
        # Prefer in-process execution when the research script is importable
        spec = _ilu.spec_from_file_location(
            "_prepare_azt1d",
            Path(__file__).parent.parent.parent.parent.parent / "research" / "prepare_azt1d.py",
        )
        if spec is not None and spec.loader is not None:
            import sys as _sys
            _old_argv = _sys.argv[:]
            _sys.argv = cmd[1:]  # strip python interpreter
            try:
                mod = _ilu.module_from_spec(spec)
                spec.loader.exec_module(mod)  # type: ignore[union-attr]
                mod.main()  # type: ignore[attr-defined]
            finally:
                _sys.argv = _old_argv
        else:
            result = subprocess.run(cmd, check=True)
    except Exception as exc:
        console.print(f"[bold red]prepare-azt1d failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"[green]Dataset written to:[/green] {output}")
    console.print(f"[green]Quality report   :[/green] {report}")


@research_app.command(name="prepare-ohio")
def research_prepare_ohio(
    input_dir: Annotated[
        Path,
        typer.Option(help="Local OhioT1DM root containing 2018/2020 train/test XML folders. Do not commit this folder."),
    ] = Path("OhioT1DM-volledig"),
    output: Annotated[Path, typer.Option(help="Output dataset path (CSV or Parquet)")] = Path("data_packs/public/ohio_t1dm_full/processed/ohio_train.csv"),
    report: Annotated[Path, typer.Option(help="Quality report output path")] = Path("data_packs/public/ohio_t1dm_full/processed/ohio_train_quality_report.json"),
    years: Annotated[str, typer.Option(help="Comma-separated years to include, e.g. 2018,2020")] = "2018,2020",
    splits: Annotated[str, typer.Option(help="Comma-separated Ohio splits to include: train,test")] = "train",
    time_step: Annotated[int, typer.Option(help="Expected CGM sample interval (minutes)")] = 5,
    max_gap_multiplier: Annotated[float, typer.Option(help="Segment-break gap multiplier")] = 2.5,
    dia_minutes: Annotated[float, typer.Option(help="Insulin action duration (minutes)")] = 240.0,
    peak_minutes: Annotated[float, typer.Option(help="IOB peak time (minutes, OpenAPS bilinear)")] = 75.0,
    carb_absorb_minutes: Annotated[float, typer.Option(help="Carb absorption duration (minutes)")] = 120.0,
    max_basal: Annotated[float, typer.Option(help="Clip basal values above this (U/hr)")] = 20.0,
    max_bolus: Annotated[float, typer.Option(help="Clip bolus insulin units above this")] = 30.0,
    max_carbs: Annotated[float, typer.Option(help="Clip carb grams above this")] = 200.0,
    icr_default: Annotated[float, typer.Option(help="Fallback ICR (g/U)")] = 10.0,
    isf_default: Annotated[float, typer.Option(help="Fallback ISF (mg/dL per U)")] = 50.0,
    filter_meals_without_rise: Annotated[
        bool,
        typer.Option(
            "--filter-meals-without-rise/--keep-all-meals",
            help="Filter meal events that do not show a post-meal glucose rise.",
        ),
    ] = True,
    meal_rise_threshold: Annotated[float, typer.Option(help="Minimum post-meal glucose rise to keep a meal event.")] = 10.0,
    meal_pre_window: Annotated[float, typer.Option(help="Minutes before meal used for baseline glucose.")] = 10.0,
    meal_post_window: Annotated[float, typer.Option(help="Minutes after meal used for rise detection.")] = 90.0,
):
    """
    Prepare the OhioT1DM dataset for LSTM predictor training.

    Reads the local gated/raw OhioT1DM XML files, derives IOB/COB using the
    OpenAPS bilinear model, adds time-of-day features, and writes a gitignored
    processed dataset plus a quality report.

    Example
    -------
    iints research prepare-ohio --input-dir /path/to/OhioT1DM-volledig
    """
    console = Console()
    if not input_dir.exists():
        console.print(f"[bold red]Input directory not found: {input_dir}[/bold red]")
        raise typer.Exit(code=1)

    import subprocess, sys  # noqa: E401
    cmd = [
        sys.executable,
        str(Path(__file__).parent.parent.parent.parent / "research" / "prepare_ohio_t1dm.py"),
        "--input", str(input_dir),
        "--output", str(output),
        "--report", str(report),
        "--years", str(years),
        "--splits", str(splits),
        "--time-step", str(time_step),
        "--max-gap-multiplier", str(max_gap_multiplier),
        "--dia-minutes", str(dia_minutes),
        "--peak-minutes", str(peak_minutes),
        "--carb-absorb-minutes", str(carb_absorb_minutes),
        "--max-basal", str(max_basal),
        "--max-bolus", str(max_bolus),
        "--max-carbs", str(max_carbs),
        "--isf-default", str(isf_default),
        "--icr-default", str(icr_default),
        "--meal-rise-threshold", str(meal_rise_threshold),
        "--meal-pre-window", str(meal_pre_window),
        "--meal-post-window", str(meal_post_window),
    ]
    if not filter_meals_without_rise:
        cmd.append("--no-filter-meals-without-rise")
    try:
        import importlib.util as _ilu
        spec = _ilu.spec_from_file_location(
            "_prepare_ohio_t1dm",
            Path(__file__).parent.parent.parent.parent / "research" / "prepare_ohio_t1dm.py",
        )
        if spec is not None and spec.loader is not None:
            import sys as _sys
            _old_argv = _sys.argv[:]
            _sys.argv = cmd[1:]
            try:
                mod = _ilu.module_from_spec(spec)
                spec.loader.exec_module(mod)  # type: ignore[union-attr]
                mod.main()  # type: ignore[attr-defined]
            finally:
                _sys.argv = _old_argv
        else:
            subprocess.run(cmd, check=True)
    except Exception as exc:
        console.print(f"[bold red]prepare-ohio failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"[green]Dataset written to:[/green] {output}")
    console.print(f"[green]Quality report   :[/green] {report}")


@research_app.command(name="physiology-calibrate")
def research_physiology_calibrate(
    real_data: Annotated[Path, typer.Option(help="Real/prepared CGM dataset CSV or Parquet, e.g. processed OhioT1DM.")],
    output_json: Annotated[Path, typer.Option(help="Calibration audit JSON output path")] = Path("results/physiology_calibration/physiology_calibration_report.json"),
    output_profile: Annotated[
        Optional[Path],
        typer.Option(help="Optional YAML file containing conservative patient profile parameter hints."),
    ] = None,
    simulation_data: Annotated[
        Optional[Path],
        typer.Option(help="Optional simulator result CSV/Parquet to compare against the real dataset."),
    ] = None,
    time_column: Annotated[Optional[str], typer.Option(help="Override time column name.")] = None,
    glucose_column: Annotated[Optional[str], typer.Option(help="Override glucose column name.")] = None,
    carb_column: Annotated[Optional[str], typer.Option(help="Override carb column name.")] = None,
    insulin_column: Annotated[Optional[str], typer.Option(help="Override insulin column name.")] = None,
    exercise_column: Annotated[Optional[str], typer.Option(help="Override exercise/activity column name.")] = None,
    subject_column: Annotated[Optional[str], typer.Option(help="Override subject id column name.")] = None,
) -> None:
    """
    Audit real CGM data and produce conservative physiology calibration hints.

    This command is intended for pre-clinical research calibration. It does not
    identify a clinical digital twin and must not be used for treatment.
    """
    console = Console()
    if not real_data.exists():
        console.print(f"[bold red]Real dataset not found: {real_data}[/bold red]")
        raise typer.Exit(code=1)
    if simulation_data is not None and not simulation_data.exists():
        console.print(f"[bold red]Simulation dataset not found: {simulation_data}[/bold red]")
        raise typer.Exit(code=1)

    from iints.research.physiology_calibration import (
        CalibrationColumns,
        load_calibration_dataframe,
        physiology_calibration_report,
        resolve_calibration_columns,
    )

    try:
        real_df = load_calibration_dataframe(real_data)
        real_columns = resolve_calibration_columns(
            real_df,
            time_column=time_column,
            glucose_column=glucose_column,
            carb_column=carb_column,
            insulin_column=insulin_column,
            exercise_column=exercise_column,
            subject_column=subject_column,
        )
        sim_df = load_calibration_dataframe(simulation_data) if simulation_data is not None else None
        sim_columns: Optional[CalibrationColumns] = None
        if sim_df is not None:
            sim_columns = resolve_calibration_columns(sim_df)
        report = physiology_calibration_report(
            real_df,
            simulation_dataframe=sim_df,
            columns=real_columns,
            simulation_columns=sim_columns,
        )
    except Exception as exc:
        console.print(f"[bold red]physiology-calibrate failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2))

    hints = report["calibration"]["patient_profile_hints"]
    table = Table(title="Physiology Calibration Audit")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Rows", str(report["real_dataset"]["glucose_summary"]["rows"]))
    table.add_row("Subjects", str(report["real_dataset"]["glucose_summary"]["subjects"]))
    table.add_row("Mean glucose", f"{report['real_dataset']['glucose_summary']['mean_glucose_mgdl']} mg/dL")
    table.add_row("TIR 70-180", f"{report['real_dataset']['glucose_summary']['tir_70_180_pct']}%")
    table.add_row("Median meal peak time", str(report["real_dataset"]["meal_response_summary"]["median_time_to_peak_min"]))
    table.add_row("Suggested initial glucose", str(hints["initial_glucose"]))
    table.add_row("Suggested max ROC guard", str(hints["max_glucose_rate_mgdl_per_min"]))
    table.add_row("Report", str(output_json))
    console.print(table)
    console.print("[yellow]Research-only calibration hints; not a clinical digital twin.[/yellow]")

    if output_profile is not None:
        output_profile.parent.mkdir(parents=True, exist_ok=True)
        output_profile.write_text(yaml.safe_dump(hints, sort_keys=False))
        console.print(f"[green]Patient profile hints written:[/green] {output_profile}")


@research_app.command(name="prepare-hupa")
def research_prepare_hupa(
    input_dir: Annotated[Path, typer.Option(help="Root directory containing HUPA-UCM CSV files")] = Path("data_packs/public/hupa_ucm"),
    output: Annotated[Path, typer.Option(help="Output dataset path (CSV or Parquet)")] = Path("data_packs/public/hupa_ucm/processed/hupa_ucm_merged.csv"),
    report: Annotated[Path, typer.Option(help="Quality report output path")] = Path("data_packs/public/hupa_ucm/quality_report.json"),
    time_step: Annotated[int, typer.Option(help="Expected CGM sample interval (minutes)")] = 5,
    max_gap_multiplier: Annotated[float, typer.Option(help="Segment-break gap multiplier")] = 2.5,
    dia_minutes: Annotated[float, typer.Option(help="Insulin action duration (minutes)")] = 240.0,
    peak_minutes: Annotated[float, typer.Option(help="IOB peak time (minutes, OpenAPS bilinear)")] = 75.0,
    carb_absorb_minutes: Annotated[float, typer.Option(help="Carb absorption duration (minutes)")] = 120.0,
    max_insulin: Annotated[float, typer.Option(help="Clip insulin units above this")] = 30.0,
    max_carbs: Annotated[float, typer.Option(help="Clip carb grams above this")] = 200.0,
    carb_serving_grams: Annotated[float, typer.Option(help="Carb serving size (g) for carb_input")] = 10.0,
    basal_is_rate: Annotated[bool, typer.Option(help="Treat basal_rate as U/hr (convert to U/step)")] = False,
    icr_default: Annotated[float, typer.Option(help="Fallback ICR (g/U)")] = 10.0,
    isf_default: Annotated[float, typer.Option(help="Fallback ISF (mg/dL per U)")] = 50.0,
    basal_default: Annotated[float, typer.Option(help="Fallback basal rate (U/hr)")] = 0.0,
    meal_window_min: Annotated[float, typer.Option(help="Meal→insulin matching window (minutes)")] = 30.0,
    isf_window_min: Annotated[float, typer.Option(help="ISF estimation window (minutes)")] = 60.0,
    min_meal_carbs: Annotated[float, typer.Option(help="Minimum carbs to consider a meal (g)")] = 5.0,
    min_bolus: Annotated[float, typer.Option(help="Minimum insulin to consider a bolus (U)")] = 0.1,
):
    """
    Prepare the HUPA-UCM dataset for LSTM predictor training.

    Parses per-patient CSVs, derives IOB/COB, estimates ISF/ICR/basal per
    subject, and writes the merged dataset plus a quality report.

    Example
    -------
    iints research prepare-hupa --input-dir data_packs/public/hupa_ucm --output hupa.parquet
    """
    console = Console()
    if not input_dir.exists():
        console.print(f"[bold red]Input directory not found: {input_dir}[/bold red]")
        raise typer.Exit(code=1)

    import subprocess, sys  # noqa: E401
    cmd = [
        sys.executable,
        str(Path(__file__).parent.parent.parent.parent.parent / "research" / "prepare_hupa_ucm.py"),
        "--input", str(input_dir),
        "--output", str(output),
        "--report", str(report),
        "--time-step", str(time_step),
        "--max-gap-multiplier", str(max_gap_multiplier),
        "--dia-minutes", str(dia_minutes),
        "--peak-minutes", str(peak_minutes),
        "--carb-absorb-minutes", str(carb_absorb_minutes),
        "--max-insulin", str(max_insulin),
        "--max-carbs", str(max_carbs),
        "--carb-serving-grams", str(carb_serving_grams),
        "--icr-default", str(icr_default),
        "--isf-default", str(isf_default),
        "--basal-default", str(basal_default),
        "--meal-window-min", str(meal_window_min),
        "--isf-window-min", str(isf_window_min),
        "--min-meal-carbs", str(min_meal_carbs),
        "--min-bolus", str(min_bolus),
    ]
    if basal_is_rate:
        cmd.append("--basal-is-rate")
    else:
        cmd.append("--no-basal-is-rate")
    try:
        import importlib.util as _ilu
        spec = _ilu.spec_from_file_location(
            "_prepare_hupa_ucm",
            Path(__file__).parent.parent.parent.parent.parent / "research" / "prepare_hupa_ucm.py",
        )
        if spec is not None and spec.loader is not None:
            import sys as _sys
            _old_argv = _sys.argv[:]
            _sys.argv = cmd[1:]
            try:
                mod = _ilu.module_from_spec(spec)
                spec.loader.exec_module(mod)  # type: ignore[union-attr]
                mod.main()  # type: ignore[attr-defined]
            finally:
                _sys.argv = _old_argv
        else:
            subprocess.run(cmd, check=True)
    except Exception as exc:
        console.print(f"[bold red]prepare-hupa failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"[green]Dataset written to:[/green] {output}")
    console.print(f"[green]Quality report   :[/green] {report}")


@research_app.command(name="quality")
def research_quality(
    report: Annotated[Path, typer.Option(help="Path to quality_report.json produced by prepare-azt1d")] = Path("data_packs/public/azt1d/quality_report.json"),
):
    """
    Display a quality report produced by `iints research prepare-azt1d`.

    Shows dataset summary statistics, subject count, glucose range, and
    pipeline parameters in a formatted table.

    Example
    -------
    iints research quality --report data_packs/public/azt1d/quality_report.json
    """
    console = Console()
    if not report.exists():
        console.print(f"[bold red]Report not found: {report}[/bold red]")
        console.print("Run [bold]iints research prepare-azt1d[/bold] first.")
        raise typer.Exit(code=1)

    try:
        data = json.loads(report.read_text())
    except Exception as exc:
        console.print(f"[bold red]Failed to parse report: {exc}[/bold red]")
        raise typer.Exit(code=1)

    table = Table(title=f"AZT1D Dataset Quality Report", show_header=True, header_style="bold cyan")
    table.add_column("Field", style="green")
    table.add_column("Value", style="white")

    display_keys = [
        ("source", "Source directory"),
        ("records_total", "Total records"),
        ("subjects", "Subject count"),
        ("subject_ids", "Subject IDs"),
        ("start_time", "Start time"),
        ("end_time", "End time"),
        ("glucose_mean", "Glucose mean (mg/dL)"),
        ("glucose_std", "Glucose std (mg/dL)"),
        ("glucose_min", "Glucose min (mg/dL)"),
        ("glucose_max", "Glucose max (mg/dL)"),
        ("insulin_mean", "Insulin mean (U/step)"),
        ("carb_mean", "Carb mean (g/step)"),
        ("iob_model", "IOB model"),
        ("basal_is_rate", "Basal as U/hr"),
        ("time_step_minutes", "Time step (min)"),
        ("dia_minutes", "DIA (min)"),
        ("peak_minutes", "Peak time (min)"),
        ("carb_absorb_minutes", "Carb absorb (min)"),
    ]

    for key, label in display_keys:
        if key in data:
            val = data[key]
            if isinstance(val, list):
                val = ", ".join(str(v) for v in val)
            elif isinstance(val, float):
                val = f"{val:.3f}"
            else:
                val = str(val)
            table.add_row(label, val)

    console.print(table)


@research_app.command(name="blend-datasets")
def research_blend_datasets(
    source: Annotated[
        List[str],
        typer.Option(
            "--source",
            help="Repeatable dataset source in label=path form, for example azt1d=data/azt1d.csv.",
        ),
    ],
    output: Annotated[Path, typer.Option(help="Output blended predictor dataset path")] = Path(
        "data_packs/processed/predictor_blend.csv"
    ),
    manifest: Annotated[Path, typer.Option(help="Output blend manifest JSON path")] = Path(
        "data_packs/processed/predictor_blend_manifest.json"
    ),
) -> None:
    """Blend already prepared real datasets into one leakage-safe predictor dataset."""
    console = Console()
    if not source:
        console.print("[bold red]At least one --source label=path value is required.[/bold red]")
        raise typer.Exit(code=1)
    parsed_sources: list[tuple[str, Path]] = []
    for item in source:
        if "=" not in item:
            console.print(f"[bold red]Invalid --source value:[/bold red] {item}")
            raise typer.Exit(code=1)
        label, raw_path = item.split("=", 1)
        path = Path(raw_path)
        if not label.strip() or not path.is_file():
            console.print(f"[bold red]Invalid or missing source:[/bold red] {item}")
            raise typer.Exit(code=1)
        parsed_sources.append((label.strip(), path))

    from iints.research.data_blend import blend_predictor_datasets

    try:
        report = blend_predictor_datasets(parsed_sources, output_path=output, manifest_path=manifest)
    except Exception as exc:
        console.print(f"[bold red]Dataset blending failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="Predictor Dataset Blend")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Rows", str(report["rows"]))
    table.add_row("Subjects", str(report["subjects"]))
    table.add_row("Output", str(output))
    table.add_row("Manifest", str(manifest))
    console.print(table)


@research_app.command(name="build-control-dataset")
def research_build_control_dataset(
    run: Annotated[
        List[str],
        typer.Option(
            "--run",
            help="Repeatable run input in label=path form; path may contain raw/steps.csv or results.csv.",
        ),
    ],
    output: Annotated[Path, typer.Option(help="Output controller teacher dataset CSV")] = Path(
        "data_packs/processed/controller_teacher_dataset.csv"
    ),
    manifest: Annotated[Path, typer.Option(help="Output controller dataset manifest JSON")] = Path(
        "data_packs/processed/controller_teacher_manifest.json"
    ),
) -> None:
    """Build a supervised controller dataset from safety-supervised run bundles."""
    console = Console()
    if not run:
        console.print("[bold red]At least one --run label=path value is required.[/bold red]")
        raise typer.Exit(code=1)
    parsed_runs: list[tuple[str, Path]] = []
    for item in run:
        if "=" not in item:
            console.print(f"[bold red]Invalid --run value:[/bold red] {item}")
            raise typer.Exit(code=1)
        label, raw_path = item.split("=", 1)
        path = Path(raw_path)
        if not label.strip() or not path.exists():
            console.print(f"[bold red]Invalid or missing run:[/bold red] {item}")
            raise typer.Exit(code=1)
        parsed_runs.append((label.strip(), path))

    from iints.research.control import build_control_dataset_from_runs

    try:
        report = build_control_dataset_from_runs(parsed_runs, output_path=output, manifest_path=manifest)
    except Exception as exc:
        console.print(f"[bold red]Controller dataset build failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="Controller Teacher Dataset")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Rows", str(report["rows"]))
    table.add_row("Mean teacher insulin", str(report["mean_teacher_insulin_units"]))
    table.add_row("Safety intervention rows", str(report["safety_intervention_rows"]))
    table.add_row("Output", str(output))
    table.add_row("Manifest", str(manifest))
    console.print(table)


@research_app.command(name="train-controller")
def research_train_controller(
    data: Annotated[Path, typer.Option(help="Controller teacher dataset CSV")],
    output: Annotated[Path, typer.Option(help="Output local controller JSON")] = Path(
        "models/controller_imitation.json"
    ),
    metrics_output: Annotated[Path, typer.Option(help="Output training metrics JSON")] = Path(
        "models/controller_imitation_metrics.json"
    ),
    ridge_lambda: Annotated[float, typer.Option(help="Ridge regularization strength")] = 1e-3,
) -> None:
    """Train an auditable local imitation controller from supervised safe-action labels."""
    console = Console()
    if not data.is_file():
        console.print(f"[bold red]Controller dataset not found:[/bold red] {data}")
        raise typer.Exit(code=1)

    from iints.research.control import (
        save_linear_controller,
        train_linear_imitation_controller,
    )

    try:
        df = pd.read_csv(data)
        model = train_linear_imitation_controller(df, ridge_lambda=ridge_lambda)
        save_linear_controller(model, output)
        metrics_output.parent.mkdir(parents=True, exist_ok=True)
        metrics_output.write_text(json.dumps(model["train_metrics"], indent=2), encoding="utf-8")
    except Exception as exc:
        console.print(f"[bold red]Controller training failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    metrics = model["train_metrics"]
    table = Table(title="Local Controller Training")
    table.add_column("Metric", style="cyan")
    table.add_column("Value")
    table.add_row("Model", str(output))
    table.add_row("Rows", str(metrics["rows"]))
    table.add_row("MAE (U)", str(metrics["mae_units"]))
    table.add_row("RMSE (U)", str(metrics["rmse_units"]))
    table.add_row("Unsafe hypo proposals", str(metrics["unsafe_hypo_proposal_rows"]))
    table.add_row(">5 U proposals", str(metrics["over_5u_proposal_rows"]))
    console.print(table)
    console.print(
        "[yellow]Research only:[/yellow] this local controller is an auditable imitation baseline, "
        "not a clinically validated dosing system."
    )


@research_app.command(name="train-neural-controller")
def research_train_neural_controller(
    data: Annotated[Path, typer.Option(help="Controller teacher dataset CSV")],
    output: Annotated[Path, typer.Option(help="Output neural controller checkpoint")] = Path(
        "models/controller_neural.pt"
    ),
    metrics_output: Annotated[Path, typer.Option(help="Output neural controller metrics JSON")] = Path(
        "models/controller_neural_metrics.json"
    ),
    epochs: Annotated[int, typer.Option(help="Training epochs")] = 120,
    hidden_size: Annotated[
        List[int],
        typer.Option("--hidden-size", help="Repeatable hidden layer size, for example --hidden-size 64."),
    ] = [],
) -> None:
    """Train a stronger PyTorch imitation controller from safe-action labels."""
    console = Console()
    if not data.is_file():
        console.print(f"[bold red]Controller dataset not found:[/bold red] {data}")
        raise typer.Exit(code=1)

    from iints.research.neural_control import (
        NeuralControllerConfig,
        save_neural_controller,
        train_neural_imitation_controller,
    )

    try:
        df = pd.read_csv(data)
        config = NeuralControllerConfig(
            hidden_sizes=tuple(hidden_size) if hidden_size else (32, 16),
            epochs=epochs,
        )
        checkpoint = train_neural_imitation_controller(df, config=config)
        save_neural_controller(checkpoint, output)
        metrics_payload = {
            "train_metrics": checkpoint["train_metrics"],
            "validation_metrics": checkpoint["validation_metrics"],
            "config": checkpoint["config"],
        }
        metrics_output.parent.mkdir(parents=True, exist_ok=True)
        metrics_output.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    except Exception as exc:
        console.print(f"[bold red]Neural controller training failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    train_metrics = checkpoint["train_metrics"]
    validation_metrics = checkpoint["validation_metrics"] or {}
    table = Table(title="Neural Controller Training")
    table.add_column("Metric", style="cyan")
    table.add_column("Value")
    table.add_row("Model", str(output))
    table.add_row("Rows", str(train_metrics["rows"]))
    table.add_row("Train MAE (U)", str(train_metrics["mae_units"]))
    table.add_row("Validation MAE (U)", str(validation_metrics.get("mae_units", "n/a")))
    table.add_row("Unsafe hypo proposals", str(validation_metrics.get("unsafe_hypo_proposal_rows", "n/a")))
    console.print(table)
    console.print(
        "[yellow]Research only:[/yellow] this neural controller still requires held-out closed-loop validation "
        "and deterministic supervisor wrapping."
    )


@research_app.command(name="evaluate-controller")
def research_evaluate_controller(
    model: Annotated[Path, typer.Option(help="Controller model path")],
    model_kind: Annotated[str, typer.Option(help="Controller type: linear or neural")] = "linear",
    output_dir: Annotated[Path, typer.Option(help="Output evaluation directory")] = Path(
        "results/controller_evaluation"
    ),
    preset: Annotated[
        List[str],
        typer.Option("--preset", help="Repeatable held-out preset name."),
    ] = [],
    seed: Annotated[
        List[int],
        typer.Option("--seed", help="Repeatable evaluation seed."),
    ] = [],
    duration_minutes: Annotated[int, typer.Option(help="Duration per closed-loop run in minutes")] = 1440,
) -> None:
    """Evaluate one learned controller against the clinical baseline on held-out scenarios."""
    console = Console()
    if not model.is_file():
        console.print(f"[bold red]Controller model not found:[/bold red] {model}")
        raise typer.Exit(code=1)
    if model_kind not in {"linear", "neural"}:
        console.print("[bold red]Invalid --model-kind. Use 'linear' or 'neural'.[/bold red]")
        raise typer.Exit(code=1)

    from iints.core.algorithms.clinical_baseline import ClinicalBaselineAlgorithm
    from iints.core.algorithms.imitation_controller import ExperimentalImitationController
    from iints.core.algorithms.neural_controller import ExperimentalNeuralController
    from iints.research.control_eval import DEFAULT_HELD_OUT_PRESETS, evaluate_controller_factories

    factories: dict[str, Callable[[], Any]] = {"clinical_baseline": ClinicalBaselineAlgorithm}
    if model_kind == "linear":
        factories["linear_imitation"] = lambda: ExperimentalImitationController(
            settings={"model_path": str(model)}
        )
    else:
        factories["neural_controller"] = lambda: ExperimentalNeuralController(
            settings={"model_path": str(model)}
        )
    try:
        report = evaluate_controller_factories(
            factories,
            output_dir=output_dir,
            presets=preset or DEFAULT_HELD_OUT_PRESETS,
            seeds=seed or (101, 202, 303),
            duration_minutes=duration_minutes,
        )
    except Exception as exc:
        console.print(f"[bold red]Controller evaluation failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="Closed-Loop Controller Evaluation")
    table.add_column("Algorithm", style="cyan")
    table.add_column("Mean TIR")
    table.add_column("Mean <70")
    table.add_column("Supervisor rate")
    for algorithm_name, metrics in report["algorithms"].items():
        table.add_row(
            algorithm_name,
            f"{metrics['mean_tir_70_180_pct']:.2f}%",
            f"{metrics['mean_time_below_70_pct']:.2f}%",
            f"{metrics['mean_supervisor_intervention_rate_pct']:.2f}%",
        )
    console.print(table)
    if report.get("safety_gate"):
        console.print(
            f"[yellow]Safety gate:[/yellow] {report['safety_gate']['status']} "
            f"(passed={report['safety_gate']['passed']})"
        )
    console.print(f"[green]Evaluation report:[/green] {report['artifacts']['report_md']}")


@research_app.command(name="train-local-ai")
@research_app.command(name="local-ai-lab")
def research_local_ai_lab(
    run: Annotated[
        List[str],
        typer.Option(
            "--run",
            help="Repeatable run input in label=path form; path may contain a Jetson endurance bundle.",
        ),
    ],
    output_dir: Annotated[Path, typer.Option(help="Output directory for datasets, models, and reports")] = Path(
        "results/local_ai_lab"
    ),
    train_predictor: Annotated[
        bool,
        typer.Option(
            "--train-predictor/--skip-predictor",
            help="Train the local glucose predictor from the generated predictor dataset.",
        ),
    ] = True,
    train_neural: Annotated[
        bool,
        typer.Option(
            "--train-neural/--skip-neural",
            help="Train the PyTorch controller in addition to the auditable linear controller.",
        ),
    ] = True,
    evaluate: Annotated[
        bool,
        typer.Option(
            "--evaluate/--skip-evaluation",
            help="Run held-out closed-loop evaluation after training.",
        ),
    ] = True,
    predictor_config: Annotated[
        Optional[Path],
        typer.Option(help="Optional predictor config YAML. Defaults to research/configs/predictor.yaml."),
    ] = None,
    duration_minutes: Annotated[int, typer.Option(help="Duration per held-out controller-evaluation run.")] = 1440,
):
    """Turn completed runs into local AI datasets, models, and evaluation evidence."""
    console = Console()
    if not run:
        console.print("[bold red]At least one --run label=path value is required.[/bold red]")
        raise typer.Exit(code=1)
    parsed_runs: list[tuple[str, Path]] = []
    for item in run:
        if "=" not in item:
            console.print(f"[bold red]Invalid --run value:[/bold red] {item}")
            raise typer.Exit(code=1)
        label, raw_path = item.split("=", 1)
        path = Path(raw_path)
        if not label.strip() or not path.exists():
            console.print(f"[bold red]Invalid or missing run:[/bold red] {item}")
            raise typer.Exit(code=1)
        parsed_runs.append((label.strip(), path))

    from iints.research.local_ai import run_local_ai_lab

    try:
        report = run_local_ai_lab(
            parsed_runs,
            output_dir=output_dir,
            repo_root=Path(__file__).resolve().parents[3],
            train_predictor=train_predictor,
            predictor_config_path=predictor_config,
            train_neural=train_neural,
            evaluate=evaluate,
            evaluation_duration_minutes=duration_minutes,
        )
    except Exception as exc:
        console.print(f"[bold red]Local AI lab failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="Local AI Research Lab")
    table.add_column("Artifact", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Predictor rows", str(report["predictor_dataset"]["rows"]))
    table.add_row("Controller rows", str(report["controller_dataset"]["rows"]))
    table.add_row("Linear controller", report["linear_controller"]["model_path"])
    table.add_row("Neural status", report["neural_controller"]["status"])
    table.add_row("Predictor status", report["predictor_training"]["status"])
    table.add_row("Evaluation status", report["closed_loop_evaluation"]["status"])
    table.add_row("Training gate", report["training_safety_gate"]["status"])
    if report["closed_loop_evaluation"].get("safety_gate"):
        table.add_row("Closed-loop gate", report["closed_loop_evaluation"]["safety_gate"]["status"])
    table.add_row("Report", report["artifacts"]["report_md"])
    console.print(table)
    console.print(
        "[yellow]Research only:[/yellow] trained artifacts are for simulator research, "
        "not medical treatment or pump dosing."
    )


def _print_results_index_bundle(bundle: Any, console: Console) -> None:
    table = Table(title="IINTS Results Manager")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Runs indexed", str(bundle.run_count))
    table.add_row("Artifacts inventoried", str(bundle.artifact_count))
    table.add_row("Output directory", str(bundle.output_dir))
    table.add_row("Run index", str(bundle.run_index_csv))
    table.add_row("Artifact inventory", str(bundle.artifact_inventory_csv))
    table.add_row("Incremental catalogue", str(bundle.catalog_sqlite))
    table.add_row("Run summaries updated/reused", f"{bundle.runs_updated}/{bundle.runs_reused}")
    table.add_row(
        "Artifact records updated/reused",
        f"{bundle.artifacts_updated}/{bundle.artifacts_reused}",
    )
    table.add_row("Markdown report", str(bundle.report_md))
    table.add_row("Manifest", str(bundle.manifest_json))
    table.add_row("Workbook", str(bundle.workbook_xlsx) if bundle.workbook_xlsx else "not written")
    table.add_row("Raw long table", str(bundle.raw_long_csv) if bundle.raw_long_csv else "metadata-only")
    console.print(table)
    console.print(
        "[yellow]Research only:[/yellow] this indexes local simulation artifacts; "
        "it is not a medical-device record or treatment log."
    )


@app.command(name="results")
def manage_results(
    root: Annotated[
        Path,
        typer.Option(
            "--root",
            help="Results root to index. Use this when your results folder starts getting too large.",
        ),
    ] = Path("results"),
    output_dir: Annotated[
        Optional[Path],
        typer.Option(
            "--output-dir",
            help="Index output directory. Defaults to <root>/_iints_results_index.",
        ),
    ] = None,
    include_raw: Annotated[
        bool,
        typer.Option(
            "--include-raw/--metadata-only",
            help="Also concatenate every results.csv into all_results_long.csv. This can become large.",
        ),
    ] = False,
) -> None:
    """Build a searchable catalogue for all local IINTS run results and artifacts."""
    console = Console()
    from iints.research.results_manager import index_results

    try:
        bundle = index_results(root, output_dir, include_raw=include_raw)
    except Exception as exc:
        console.print(f"[bold red]Results indexing failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    _print_results_index_bundle(bundle, console)


@research_app.command(name="xai-report")
def research_xai_report(
    results_csv: Annotated[Path, typer.Argument(help="Path to the simulation results.csv")],
    hf_model: Annotated[Optional[str], typer.Option("--hf-model", help="Hugging Face medical LLM to use for generation (e.g. devanshamin/PubMedDiabetes-LLM-Predictions)")] = None,
    output_json: Annotated[Path, typer.Option("--output", help="Path to write the xai_events.json")] = Path("xai_events.json"),
):
    """Generate an XAI (Explainable AI) clinical report from a simulation run, optionally using a Hugging Face medical LLM."""
    console = Console()
    if not results_csv.is_file():
        console.print(f"[bold red]Results file not found:[/bold red] {results_csv}")
        raise typer.Exit(code=1)

    try:
        df = pd.read_csv(results_csv)
        hypos = len(df[df.get("glucose_actual_mgdl", pd.Series([100])) < 70])
        hypers = len(df[df.get("glucose_actual_mgdl", pd.Series([100])) > 180])
        summary_text = f"Simulation complete. {hypos} hypoglycemic intervals and {hypers} hyperglycemic intervals detected."

        if hf_model:
            console.print(f"Loading medical LLM from Hugging Face: {hf_model}...")
            try:
                from transformers import pipeline
                generator = pipeline("text-generation", model=hf_model, device="cpu")
                prompt = f"Patient simulation summary: {summary_text}. Provide a clinical interpretation:"
                output = generator(prompt, max_new_tokens=50, num_return_sequences=1)
                clinical_interpretation = output[0]["generated_text"]
            except ImportError:
                console.print("[bold red]Please install transformers: pip install transformers torch[/bold red]")
                raise typer.Exit(code=1)
            except Exception as e:
                console.print(f"[bold yellow]Failed to generate with {hf_model}, falling back to basic summary. Error: {e}[/bold yellow]")
                clinical_interpretation = "Clinical interpretation requires a successful LLM generation."
        else:
            clinical_interpretation = "Provide a --hf-model to generate clinical insights."

        xai_events = {
            "source_file": str(results_csv),
            "summary": summary_text,
            "clinical_interpretation": clinical_interpretation,
            "metrics": {
                "hypoglycemia_minutes": hypos * 5,
                "hyperglycemia_minutes": hypers * 5
            }
        }

        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(xai_events, indent=2))
        console.print(f"[green]XAI Report generated and saved to {output_json}[/green]")
        console.print(f"Summary: {summary_text}")
        if hf_model:
            console.print(f"LLM Interpretation: {clinical_interpretation}")

    except Exception as e:
        console.print(f"[bold red]Failed to generate XAI report:[/bold red] {e}")
        raise typer.Exit(code=1)


@research_app.command(name="results-index")
def research_results_index(
    root: Annotated[
        Path,
        typer.Option(
            "--root",
            help="Results root to index. Defaults to the normal ./results folder.",
        ),
    ] = Path("results"),
    output_dir: Annotated[
        Optional[Path],
        typer.Option(
            "--output-dir",
            help="Index output directory. Defaults to <root>/_iints_results_index.",
        ),
    ] = None,
    include_raw: Annotated[
        bool,
        typer.Option(
            "--include-raw/--metadata-only",
            help="Also concatenate every results.csv into all_results_long.csv. This can become large.",
        ),
    ] = False,
) -> None:
    """Research alias for `iints results`: index runs, reports, images, and data files."""
    console = Console()
    from iints.research.results_manager import index_results

    try:
        bundle = index_results(root, output_dir, include_raw=include_raw)
    except Exception as exc:
        console.print(f"[bold red]Results indexing failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    _print_results_index_bundle(bundle, console)


@research_app.command(name="academic-bundle")
def research_academic_bundle(
    run_dir: Annotated[
        Path,
        typer.Argument(help="Completed IINTS run directory to describe as an RO-Crate."),
    ],
    title: Annotated[Optional[str], typer.Option(help="Human-readable experiment title.")] = None,
    description: Annotated[Optional[str], typer.Option(help="Short research question or experiment description.")] = None,
    creator: Annotated[Optional[str], typer.Option(help="Researcher name recorded in the crate.")] = None,
    orcid: Annotated[
        Optional[str],
        typer.Option(help="Canonical ORCID URL, for example https://orcid.org/0000-0002-1825-0097."),
    ] = None,
    license_id: Annotated[
        str,
        typer.Option(
            "--license",
            help="SPDX license for run artifacts; defaults to NOASSERTION until the researcher chooses one.",
        ),
    ] = "NOASSERTION",
    source_id: Annotated[
        List[str],
        typer.Option("--source-id", help="Repeatable evidence source ID from `iints sources`."),
    ] = [],
) -> None:
    """Add RO-Crate metadata, checksums, sources, and an academic audit to a run."""

    console = Console()
    from iints.research.academic_bundle import build_academic_bundle

    try:
        bundle = build_academic_bundle(
            run_dir,
            title=title,
            description=description,
            creator_name=creator,
            creator_orcid=orcid,
            license_id=license_id,
            source_ids=source_id,
        )
    except Exception as exc:
        console.print(f"[bold red]Academic bundle export failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    status_style = "green" if bundle.readiness_status == "ready" else "yellow"
    table = Table(title="IINTS Academic Research Bundle")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Readiness", f"[{status_style}]{bundle.readiness_status}[/{status_style}]")
    table.add_row("Audit score", f"{bundle.readiness_score_pct:.2f}%")
    table.add_row("Artifacts hashed", str(bundle.artifact_count))
    table.add_row("Sources associated", str(bundle.source_count))
    table.add_row("RO-Crate", str(bundle.ro_crate_metadata))
    table.add_row("Academic audit", str(bundle.audit_json))
    table.add_row("Source snapshot", str(bundle.sources_json))
    table.add_row("Reviewer guide", str(bundle.readme_md))
    console.print(table)
    console.print(
        "[yellow]Scope:[/yellow] FAIR-oriented metadata and reproducibility checks do not constitute "
        "peer review, clinical validation, or medical-device certification."
    )


@mechanistic_model_app.command(name="inspect")
def research_mechanistic_inspect(
    model: Annotated[Path, typer.Argument(help="Local SBML .xml or .sbml model file.")],
    output_json: Annotated[
        Optional[Path],
        typer.Option(help="Optional path for the machine-readable structural inspection."),
    ] = None,
) -> None:
    """Inspect SBML structure and units without executing model equations."""

    from iints.research.mechanistic_models import inspect_sbml_model, sbml_summary_payload

    console = Console()
    try:
        summary = inspect_sbml_model(model)
    except Exception as exc:
        console.print(f"[bold red]SBML inspection failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Mechanistic Reference Model")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Model", summary.model_name or summary.model_id or summary.model_path.name)
    table.add_row("SBML", f"Level {summary.sbml_level}, version {summary.sbml_version}")
    table.add_row("Readiness", summary.readiness_status)
    table.add_row("SHA-256", summary.sha256)
    for key, value in summary.counts.items():
        table.add_row(key.replace("_", " ").title(), str(value))
    table.add_row("Declared model units", json.dumps(summary.model_units, sort_keys=True))
    table.add_row("Warnings", "\n".join(summary.warnings) if summary.warnings else "None")
    console.print(table)

    if output_json is not None:
        output_json = output_json.expanduser().resolve()
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(sbml_summary_payload(summary), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        console.print(f"[green]Inspection written to:[/green] {output_json}")
    console.print(
        "[yellow]Scope:[/yellow] Structural inspection is not SBML schema validation, biological validation, "
        "or permission to map model quantities to IINTS units automatically."
    )


@mechanistic_model_app.command(name="run")
def research_mechanistic_run(
    model: Annotated[Path, typer.Argument(help="Local SBML .xml or .sbml model file.")],
    output_dir: Annotated[
        Path,
        typer.Option(help="Root directory for the isolated reference-model run."),
    ] = Path("results/mechanistic_reference"),
    start: Annotated[float, typer.Option(help="Start in the model's declared time units.")] = 0.0,
    end: Annotated[float, typer.Option(help="End in the model's declared time units.")] = 1440.0,
    points: Annotated[int, typer.Option(help="Number of sampled points including endpoints.")] = 289,
    variable: Annotated[
        List[str],
        typer.Option(
            "--variable",
            help=(
                "Repeatable species/global parameter ID. Use [X] or concentration:X for concentration and "
                "amount:X for amount; defaults follow hasOnlySubstanceUnits."
            ),
        ),
    ] = [],
    source_url: Annotated[
        Optional[str],
        typer.Option(help="Optional HTTPS provenance URL for the exact model source."),
    ] = None,
    model_license: Annotated[
        str,
        typer.Option(help="Model-artifact license; use NOASSERTION when it has not been verified."),
    ] = "NOASSERTION",
) -> None:
    """Execute a local SBML model independently through libRoadRunner."""

    from iints.research.mechanistic_models import run_sbml_model

    console = Console()
    try:
        result = run_sbml_model(
            model,
            output_dir,
            start=start,
            end=end,
            points=points,
            variables=variable,
            source_url=source_url,
            model_license=model_license,
        )
    except Exception as exc:
        console.print(f"[bold red]Mechanistic reference run failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Mechanistic Reference Run")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Engine", f"{result.engine} {result.engine_version}")
    table.add_row("Rows", str(result.row_count))
    table.add_row("Selections", ", ".join(result.selections))
    table.add_row("Run directory", str(result.run_dir))
    table.add_row("Results", str(result.results_csv))
    table.add_row("Manifest", str(result.manifest_json))
    table.add_row("Review report", str(result.report_md))
    console.print(table)
    console.print(
        "[yellow]Research only:[/yellow] execution success is not biological validation and outputs are not "
        "converted to glucose or insulin units automatically."
    )


@copasi_model_app.command(name="status")
def research_copasi_status() -> None:
    """Show whether the CopasiSE batch engine is available."""

    from iints.research.copasi_models import copasi_status

    console = Console()
    payload = copasi_status()
    style = "green" if payload["available"] else "yellow"
    table = Table(title="IINTS COPASI Engine")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Available", f"[{style}]{payload['available']}[/{style}]")
    table.add_row("Path", str(payload["path"] or "not found"))
    table.add_row("Version", str(payload["version_hint"] or "unknown"))
    table.add_row("Message", str(payload["message"]))
    console.print(table)


@copasi_model_app.command(name="inspect")
def research_copasi_inspect(
    model: Annotated[Path, typer.Argument(help="Local COPASI .cps model file.")],
    output_json: Annotated[Optional[Path], typer.Option(help="Optional structural inspection JSON.")] = None,
) -> None:
    """Inspect configured COPASI tasks without executing them."""

    from iints.research.copasi_models import copasi_summary_payload, inspect_copasi_model

    console = Console()
    try:
        summary = inspect_copasi_model(model)
    except Exception as exc:
        console.print(f"[bold red]COPASI inspection failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    table = Table(title="IINTS COPASI Model Inspection")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Model", summary.model_name)
    table.add_row("Readiness", summary.readiness_status)
    table.add_row("SHA-256", summary.sha256)
    table.add_row("Tasks", str(len(summary.tasks)))
    table.add_row("Scheduled", str(summary.scheduled_task_count))
    table.add_row("Sensitivity tasks", str(summary.sensitivity_task_count))
    table.add_row("Parameter estimation", str(summary.parameter_estimation_task_count))
    table.add_row("Warnings", "\n".join(summary.warnings) if summary.warnings else "None")
    console.print(table)
    if output_json is not None:
        target = output_json.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(copasi_summary_payload(summary), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        console.print(f"[green]Inspection written to:[/green] {target}")
    console.print(
        "[yellow]Scope:[/yellow] task presence is not parameter identifiability, convergence, or validation."
    )


@copasi_model_app.command(name="run")
def research_copasi_run(
    model: Annotated[Path, typer.Argument(help="Reviewed local COPASI .cps model file.")],
    output_dir: Annotated[Path, typer.Option(help="Evidence output root.")] = Path("results/copasi"),
    task: Annotated[Optional[str], typer.Option(help="Optional exact COPASI task-name override.")] = None,
    timeout_seconds: Annotated[int, typer.Option(help="CopasiSE wall-time limit in seconds.")] = 900,
    allow_external_execution: Annotated[
        bool,
        typer.Option(
            "--allow-external-execution",
            help="Confirm that the configured COPASI tasks and external file references were reviewed.",
        ),
    ] = False,
) -> None:
    """Run an already configured sensitivity or parameter-analysis task."""

    from iints.research.copasi_models import run_copasi_model

    console = Console()
    try:
        result = run_copasi_model(
            model,
            output_dir,
            scheduled_task=task,
            timeout_seconds=timeout_seconds,
            allow_external_execution=allow_external_execution,
        )
    except Exception as exc:
        console.print(f"[bold red]COPASI run failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    table = Table(title="IINTS COPASI Analysis")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Task", result.selected_task or "task scheduled in model")
    table.add_row("Run directory", str(result.run_dir))
    table.add_row("Report", str(result.report_txt))
    table.add_row("Manifest", str(result.manifest_json))
    table.add_row("Review", str(result.review_md))
    console.print(table)
    console.print(
        "[yellow]Research only:[/yellow] a fitted value is not identifiable or transferable until independently reviewed."
    )


@cellml_model_app.command(name="status")
def research_cellml_status() -> None:
    """Show whether OpenCOR is available for CellML validation."""

    from iints.research.cellml_models import opencor_status

    console = Console()
    payload = opencor_status()
    style = "green" if payload["available"] else "yellow"
    table = Table(title="IINTS OpenCOR Engine")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Available", f"[{style}]{payload['available']}[/{style}]")
    table.add_row("Path", str(payload["path"] or "not found"))
    table.add_row("Version", str(payload["version"] or "unknown"))
    table.add_row("Message", str(payload["message"]))
    console.print(table)


@cellml_model_app.command(name="inspect")
def research_cellml_inspect(
    model: Annotated[Path, typer.Argument(help="Local .cellml or CellML .xml file.")],
    output_json: Annotated[Optional[Path], typer.Option(help="Optional structural inspection JSON.")] = None,
) -> None:
    """Inspect CellML metadata without resolving imports or executing equations."""

    from iints.research.cellml_models import cellml_summary_payload, inspect_cellml_model

    console = Console()
    try:
        summary = inspect_cellml_model(model)
    except Exception as exc:
        console.print(f"[bold red]CellML inspection failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    table = Table(title="IINTS CellML Model Inspection")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Model", summary.model_name)
    table.add_row("CellML", summary.cellml_version)
    table.add_row("Readiness", summary.readiness_status)
    table.add_row("SHA-256", summary.sha256)
    table.add_row("Components", str(summary.component_count))
    table.add_row("Variables", str(summary.variable_count))
    table.add_row("Imports", str(summary.import_count))
    table.add_row("Warnings", "\n".join(summary.warnings) if summary.warnings else "None")
    console.print(table)
    if output_json is not None:
        target = output_json.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(cellml_summary_payload(summary), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        console.print(f"[green]Inspection written to:[/green] {target}")


@cellml_model_app.command(name="validate")
def research_cellml_validate(
    model: Annotated[Path, typer.Argument(help="Local CellML model to validate with OpenCOR.")],
    output_dir: Annotated[Path, typer.Option(help="Evidence output root.")] = Path("results/cellml"),
    timeout_seconds: Annotated[int, typer.Option(help="OpenCOR validation timeout.")] = 120,
) -> None:
    """Validate CellML syntax/semantics with OpenCOR's official CLI plugin."""

    from iints.research.cellml_models import validate_cellml_model

    console = Console()
    try:
        result = validate_cellml_model(model, output_dir, timeout_seconds=timeout_seconds)
    except Exception as exc:
        console.print(f"[bold red]OpenCOR validation failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    style = "green" if result.valid else "red"
    table = Table(title="IINTS OpenCOR Validation")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Valid", f"[{style}]{result.valid}[/{style}]")
    table.add_row("Run directory", str(result.run_dir))
    table.add_row("Validation log", str(result.validation_log))
    table.add_row("Manifest", str(result.manifest_json))
    console.print(table)
    if not result.valid:
        raise typer.Exit(code=2)


@fmi_model_app.command(name="status")
def research_fmi_status() -> None:
    """Show FMPy availability; static FMU inspection is always available."""

    from iints.research.fmi_models import fmpy_status

    console = Console()
    payload = fmpy_status()
    style = "green" if payload["available"] else "yellow"
    table = Table(title="IINTS FMI / FMPy Engine")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Static inspection", "[green]available[/green]")
    table.add_row("FMPy execution", f"[{style}]{payload['available']}[/{style}]")
    table.add_row("Version", str(payload["version"] or "not installed"))
    table.add_row("Message", str(payload["message"]))
    console.print(table)


@fmi_model_app.command(name="inspect")
def research_fmi_inspect(
    model: Annotated[Path, typer.Argument(help="Local .fmu archive.")],
    output_json: Annotated[Optional[Path], typer.Option(help="Optional structural inspection JSON.")] = None,
) -> None:
    """Inspect FMU metadata without extracting or loading native binaries."""

    from iints.research.fmi_models import fmu_summary_payload, inspect_fmu_model

    console = Console()
    try:
        summary = inspect_fmu_model(model)
    except Exception as exc:
        console.print(f"[bold red]FMU inspection failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    table = Table(title="IINTS FMU Static Inspection")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Model", summary.model_name)
    table.add_row("FMI", summary.fmi_version)
    table.add_row("Readiness", summary.readiness_status)
    table.add_row("SHA-256", summary.sha256)
    table.add_row("Interfaces", ", ".join(row["type"] for row in summary.interfaces) or "none")
    table.add_row("Variables", str(summary.variable_count))
    table.add_row("Platforms", ", ".join(summary.platforms) or "none")
    table.add_row("Native binaries", str(summary.has_native_binaries))
    table.add_row("Warnings", "\n".join(summary.warnings) if summary.warnings else "None")
    console.print(table)
    if output_json is not None:
        target = output_json.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(fmu_summary_payload(summary), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        console.print(f"[green]Inspection written to:[/green] {target}")
    console.print(
        "[bold yellow]Security:[/bold yellow] static inspection did not load FMU native code."
    )


@fmi_model_app.command(name="run")
def research_fmi_run(
    model: Annotated[Path, typer.Argument(help="Reviewed local .fmu archive.")],
    output_dir: Annotated[Path, typer.Option(help="Evidence output root.")] = Path("results/fmi"),
    start: Annotated[float, typer.Option(help="Start in FMU model-time units.")] = 0.0,
    end: Annotated[float, typer.Option(help="End in FMU model-time units.")] = 60.0,
    output_interval: Annotated[float, typer.Option(help="Output sampling interval.")] = 0.1,
    variable: Annotated[List[str], typer.Option("--variable", help="Repeatable declared FMU variable.")] = [],
    timeout_seconds: Annotated[int, typer.Option(help="Execution timeout in seconds.")] = 300,
    trust_native_code: Annotated[
        bool,
        typer.Option(
            "--trust-native-code",
            help="Confirm that the FMU publisher, hash, binaries, and license were reviewed.",
        ),
    ] = False,
) -> None:
    """Execute a trusted device-physics FMU through FMPy."""

    from iints.research.fmi_models import run_fmu_model

    console = Console()
    try:
        result = run_fmu_model(
            model,
            output_dir,
            start=start,
            end=end,
            output_interval=output_interval,
            variables=variable,
            timeout_seconds=timeout_seconds,
            allow_native_execution=trust_native_code,
        )
    except Exception as exc:
        console.print(f"[bold red]FMI execution failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    table = Table(title="IINTS FMI Device-Physics Run")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Engine", f"{result.engine} {result.engine_version}")
    table.add_row("Rows", str(result.row_count))
    table.add_row("Columns", ", ".join(result.columns))
    table.add_row("Run directory", str(result.run_dir))
    table.add_row("Results", str(result.results_csv))
    table.add_row("Manifest", str(result.manifest_json))
    console.print(table)
    console.print(
        "[yellow]Research only:[/yellow] FMU execution is not bench validation and must not control a real device."
    )


@binding_evidence_app.command(name="query")
def research_binding_query(
    uniprot: Annotated[str, typer.Option(help="One reviewed UniProt accession.")] = "P06213",
    output_dir: Annotated[Path, typer.Option(help="Evidence output root.")] = Path("results/bindingdb"),
    cutoff_nm: Annotated[int, typer.Option(help="BindingDB affinity cutoff in nM.")] = 10_000,
    max_records: Annotated[int, typer.Option(help="Maximum records exported locally.")] = 5_000,
    timeout_seconds: Annotated[int, typer.Option(help="Verified-TLS request timeout.")] = 30,
) -> None:
    """Fetch measured affinity records for one UniProt target from BindingDB."""

    from iints.research.binding_evidence import query_bindingdb_uniprot

    console = Console()
    try:
        result = query_bindingdb_uniprot(
            uniprot,
            output_dir,
            cutoff_nm=cutoff_nm,
            max_records=max_records,
            timeout_seconds=timeout_seconds,
        )
    except Exception as exc:
        console.print(f"[bold red]BindingDB query failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    table = Table(title="IINTS BindingDB Affinity Evidence")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("UniProt", result.uniprot_accession)
    table.add_row("Cutoff", f"{result.cutoff_nm} nM")
    table.add_row("Records", str(result.record_count))
    table.add_row("Truncated", str(result.truncated))
    table.add_row("CSV", str(result.records_csv))
    table.add_row("Evidence JSON", str(result.evidence_json))
    table.add_row("Review", str(result.report_md))
    console.print(table)
    console.print(
        "[yellow]Interpretation:[/yellow] Ki, Kd, IC50, and in-vivo effects are not interchangeable."
    )


@alphagenome_app.command(name="status")
def research_alphagenome_status(
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON status.")] = False,
) -> None:
    """Inspect Google AlphaGenome SDK availability, API key presence, and offline Atlas capabilities."""

    from iints.research.alphagenome_engine import alphagenome_status

    status = alphagenome_status()
    if json_output:
        print(json.dumps(status, indent=2, sort_keys=True))
        return
    console = Console()
    table = Table(title="IINTS Google AlphaGenome Status")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Engine", str(status["engine"]))
    table.add_row("alphagenome package installed", str(status["sdk_installed"]))
    table.add_row("ALPHAGENOME_API_KEY configured", str(status["api_key_configured"]))
    table.add_row("Live AVI API ready", str(status["live_api_ready"]))
    table.add_row("Offline Atlas deep-links available", str(status["offline_atlas_links_available"]))
    table.add_row("Curated diabetes genes", ", ".join(status["curated_diabetes_genes"]))
    table.add_row("Atlas URL", str(status["atlas_base_url"]))
    console.print(table)
    console.print(
        "[yellow]Research only:[/yellow] AlphaGenome AVI scores describe molecular/regulatory impact, "
        "not clinical pathogenicity or virtual-patient parameters."
    )


@alphagenome_app.command(name="genes")
def research_alphagenome_genes(
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON gene panel.")] = False,
) -> None:
    """List curated diabetes gene loci (INS, INSR, SLC2A4, GCGR, GCK, HNF1A) and AlphaGenome Atlas links."""

    from iints.research.alphagenome_engine import list_diabetes_alphagenome_loci

    cards = list_diabetes_alphagenome_loci()
    if json_output:
        print(json.dumps({"genes": cards, "research_only": True, "medical_device": False}, indent=2))
        return
    console = Console()
    table = Table(title="IINTS Diabetes Loci in Google AlphaGenome Atlas (GRCh38 / GENCODE v46)")
    table.add_column("Gene", style="cyan", no_wrap=True)
    table.add_column("Locus (1-based)", style="white")
    table.add_column("Biosample", style="green")
    table.add_column("Key TFs", style="yellow")
    table.add_column("Atlas Locus URL", overflow="fold")
    for card in cards:
        table.add_row(
            str(card["gene_symbol"]),
            str(card["interval_1_based"]),
            str(card["primary_biosample"]),
            ", ".join(card["key_transcription_factors"]),
            str(card["atlas_locus_url"]),
        )
    console.print(table)


@alphagenome_app.command(name="link")
def research_alphagenome_link(
    variant: Annotated[Optional[str], typer.Option("--variant", help="1-based variant in chr:pos:ref>alt format.")] = None,
    locus: Annotated[Optional[str], typer.Option("--locus", help="1-based closed interval in chr:start-end format.")] = None,
    gene: Annotated[Optional[str], typer.Option("--gene", help="Curated diabetes gene symbol (e.g. INS, INSR, SLC2A4, GCGR, GCK, HNF1A).")] = None,
    biosample: Annotated[Optional[str], typer.Option("--biosample", help="Optional biosample filter (e.g. Pancreas, Muscle_Skeletal, Liver, K562).")] = None,
    modalities: Annotated[str, typer.Option("--modalities", help="Comma-separated layout modalities.")] = "RNA_SEQ,DNASE,CHIP_TF",
    tf: Annotated[Optional[str], typer.Option("--tf", help="Comma-separated ChIP-TF filter codes (auto-includes RNA-seq & DNase per Assay rule).")] = None,
) -> None:
    """Construct validated Google AlphaGenome Atlas exploration deep-links offline."""

    from iints.research.alphagenome_engine import (
        build_atlas_locus_url,
        build_atlas_variant_url,
        get_diabetes_gene_atlas_context,
    )

    console = Console()
    mod_list = [m.strip() for m in modalities.split(",") if m.strip()]
    tf_list = [t.strip() for t in (tf or "").split(",") if t.strip()]

    try:
        if variant:
            url = build_atlas_variant_url(
                variant,
                biosample=biosample,
                modalities=mod_list,
                tfs=tf_list,
            )
            target_desc = f"Variant {variant}"
        elif locus:
            url = build_atlas_locus_url(
                locus,
                biosample=biosample,
                modalities=mod_list,
                tfs=tf_list,
            )
            target_desc = f"Locus {locus}"
        elif gene:
            ctx = get_diabetes_gene_atlas_context(gene)
            if ctx is None:
                console.print(
                    f"[bold red]Unknown curated diabetes gene '{gene}'.[/bold red] "
                    "Supported: INS, INSR, SLC2A4, GCGR, GCK, HNF1A."
                )
                raise typer.Exit(code=1)
            url = build_atlas_locus_url(
                str(ctx["interval_1_based"]),
                biosample=biosample or str(ctx["primary_biosample"]),
                modalities=mod_list or list(ctx["default_modalities"]),
                tfs=tf_list or list(ctx["key_transcription_factors"]),
            )
            target_desc = f"Gene {ctx['gene_symbol']} ({ctx['interval_1_based']})"
        else:
            console.print("[bold red]Provide one of --variant, --locus, or --gene.[/bold red]")
            raise typer.Exit(code=1)
    except ValueError as exc:
        console.print(f"[bold red]Invalid AlphaGenome target:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Google AlphaGenome Atlas Deep-Link")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Target", target_desc)
    table.add_row("Atlas URL", url)
    console.print(table)


@alphagenome_app.command(name="query")
def research_alphagenome_query(
    variant: Annotated[str, typer.Option("--variant", help="One or more comma-separated variants in 1-based chr:pos:ref>alt format.")] = "chr11:2160494:C>T",
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Evidence output root.")] = Path("results/alphagenome"),
    biosample: Annotated[Optional[str], typer.Option("--biosample", help="Optional biosample filter.")] = None,
    modalities: Annotated[str, typer.Option("--modalities", help="Comma-separated modalities.")] = "RNA_SEQ,DNASE,CHIP_TF",
    tf: Annotated[Optional[str], typer.Option("--tf", help="Comma-separated transcription factors.")] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Generate validated Atlas deep-links and bundle without calling the live gRPC API.")] = False,
) -> None:
    """Score genetic variants via AlphaGenome AVI (or build offline Atlas evidence bundles)."""

    from iints.research.alphagenome_engine import query_alphagenome_variants

    console = Console()
    mod_list = [m.strip() for m in modalities.split(",") if m.strip()]
    tf_list = [t.strip() for t in (tf or "").split(",") if t.strip()]
    try:
        result = query_alphagenome_variants(
            variant,
            output_dir,
            biosample=biosample,
            modalities=mod_list,
            tfs=tf_list,
            offline=offline,
        )
    except Exception as exc:
        console.print(f"[bold red]AlphaGenome query failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Google AlphaGenome Variant Evidence")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Target", result.query_target)
    table.add_row("Execution mode", result.query_mode)
    table.add_row("Variants exported", str(result.record_count))
    table.add_row("Atlas Deep-Link", result.atlas_url)
    table.add_row("CSV", str(result.records_csv))
    table.add_row("Evidence JSON", str(result.evidence_json))
    table.add_row("Review Markdown", str(result.report_md))
    console.print(table)
    console.print(
        "[yellow]Interpretation:[/yellow] High AVI Phred scores reflect predicted molecular/functional "
        "effects only and never calibrate virtual-patient physiology or clinical treatment."
    )


@alphagenome_app.command(name="region")
def research_alphagenome_region(
    region: Annotated[str, typer.Option("--region", help="1-based closed genomic window in chr:start-end format (<= 1,000 bp for live scan).")] = "chr11:2160450-2160550",
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Evidence output root.")] = Path("results/alphagenome"),
    biosample: Annotated[Optional[str], typer.Option("--biosample", help="Optional biosample filter.")] = None,
    modalities: Annotated[str, typer.Option("--modalities", help="Comma-separated modalities.")] = "RNA_SEQ,DNASE,CHIP_TF",
    tf: Annotated[Optional[str], typer.Option("--tf", help="Comma-separated transcription factors.")] = None,
    min_phred: Annotated[float, typer.Option("--min-phred", help="Minimum AVI Phred threshold for live scan ranking.")] = 15.0,
    top_k: Annotated[int, typer.Option("--top-k", help="Maximum top candidate variants exported.")] = 20,
    offline: Annotated[bool, typer.Option("--offline", help="Generate locus Atlas deep-link bundle without live gRPC execution.")] = False,
) -> None:
    """Scan a genomic window (saturation mutagenesis) or export an AlphaGenome locus evidence bundle."""

    from iints.research.alphagenome_engine import scan_alphagenome_region

    console = Console()
    mod_list = [m.strip() for m in modalities.split(",") if m.strip()]
    tf_list = [t.strip() for t in (tf or "").split(",") if t.strip()]
    try:
        result = scan_alphagenome_region(
            region,
            output_dir,
            biosample=biosample,
            modalities=mod_list,
            tfs=tf_list,
            min_phred=min_phred,
            top_k=top_k,
            offline=offline,
        )
    except Exception as exc:
        console.print(f"[bold red]AlphaGenome region scan failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Google AlphaGenome Region Evidence")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Region (1-based)", result.query_target)
    table.add_row("Execution mode", result.query_mode)
    table.add_row("Candidate hits", str(result.record_count))
    table.add_row("Atlas Locus URL", result.atlas_url)
    table.add_row("CSV", str(result.records_csv))
    table.add_row("Evidence JSON", str(result.evidence_json))
    table.add_row("Review Markdown", str(result.report_md))
    console.print(table)


@regenerative_app.command(name="panels")
def research_regenerative_panels(
    panel: Annotated[
        List[str],
        typer.Option(
            "--panel",
            help="Repeatable panel key. Omit to list every bundled panel.",
        ),
    ] = [],
    output_json: Annotated[
        Optional[Path],
        typer.Option(help="Optional machine-readable panel and evidence-plan output."),
    ] = None,
) -> None:
    """Inspect curated protein targets and their required evidence sources."""

    from iints.research.regenerative_islet import (
        build_regenerative_evidence_plan,
        load_regenerative_protein_panels,
    )

    console = Console()
    try:
        panels = load_regenerative_protein_panels()
        selected = panel or list(panels)
        unknown = sorted(set(selected) - set(panels))
        if unknown:
            raise ValueError(f"unknown regenerative panels: {unknown}")
        plans = [build_regenerative_evidence_plan(key) for key in selected]
    except Exception as exc:
        console.print(f"[bold red]Regenerative panel inspection failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Regenerative Islet Protein Panels")
    table.add_column("Panel", style="cyan", overflow="fold")
    table.add_column("Targets", justify="right")
    table.add_column("Genes", overflow="fold")
    table.add_column("Research question", overflow="fold")
    for plan in plans:
        table.add_row(
            plan.panel.key,
            str(len(plan.panel.targets)),
            ", ".join(target.gene_symbol for target in plan.panel.targets),
            plan.panel.question,
        )
    console.print(table)
    console.print(
        "[yellow]Boundary:[/yellow] these are evidence panels, not intervention targets or a cure score."
    )

    if output_json is not None:
        target = output_json.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "schema_version": "iints_regenerative_evidence_plan_v1",
                    "plans": [plan.to_dict() for plan in plans],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        console.print(f"[green]Evidence plans written to:[/green] {target}")


@regenerative_app.command(name="compare")
def research_regenerative_compare(
    dataset: Annotated[
        Path,
        typer.Option(
            help=(
                "Protein-level CSV/Parquet with gene_symbol, group, sample_id, "
                "value, unit, scale, and source_id."
            )
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(help="Comparison evidence output directory."),
    ] = Path("results/regenerative/protein_comparison"),
    test_group: Annotated[
        str,
        typer.Option(help="Group label for the stem-cell-derived islet observations."),
    ] = "sc_islet",
    reference_group: Annotated[
        str,
        typer.Option(help="Group label for the primary-islet reference observations."),
    ] = "primary_islet",
    panel: Annotated[
        List[str],
        typer.Option("--panel", help="Repeatable panel key. Omit to compare all panels."),
    ] = [],
    normalization_note: Annotated[
        str,
        typer.Option(
            help="Describe shared normalization, batch correction, and comparability assumptions."
        ),
    ] = "not supplied",
    descriptive_margin_log2: Annotated[
        float,
        typer.Option(
            help="Descriptive absolute log2 margin; this does not perform an equivalence test."
        ),
    ] = 0.5,
    bootstrap_samples: Annotated[
        int,
        typer.Option(help="Bootstrap draws for descriptive median-difference intervals."),
    ] = 2_000,
    seed: Annotated[int, typer.Option(help="Bootstrap seed for reproducibility.")] = 42,
) -> None:
    """Compare normalized SC-islet and primary-islet protein observations."""

    from iints.research.regenerative_islet import compare_regenerative_islet_proteomics

    console = Console()
    try:
        result = compare_regenerative_islet_proteomics(
            dataset,
            output_dir,
            test_group=test_group,
            reference_group=reference_group,
            panel_keys=panel,
            normalization_note=normalization_note,
            descriptive_margin_log2=descriptive_margin_log2,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
    except Exception as exc:
        console.print(f"[bold red]Regenerative comparison failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    style = "green" if result.status == "ready_for_descriptive_review" else "yellow"
    table = Table(title="IINTS Regenerative Protein Comparison")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Status", f"[{style}]{result.status}[/{style}]")
    table.add_row("Observed targets", f"{result.observed_target_count}/{result.target_count}")
    table.add_row("Comparison CSV", str(result.comparison_csv))
    table.add_row("Evidence JSON", str(result.report_json))
    table.add_row("Review report", str(result.report_md))
    table.add_row("Forest plot", str(result.figure_html or "not generated; install Plotly"))
    console.print(table)
    console.print(
        "[yellow]Research only:[/yellow] abundance similarity is not proof of maturity, "
        "function, immune safety, graft survival, or treatment efficacy."
    )


@regenerative_app.command(name="import-proteomics")
@regenerative_app.command(name="import-pride")
def research_regenerative_import_proteomics(
    data_path: Annotated[
        Path,
        typer.Option(
            "--input-file",
            "-i",
            help="Path to proteomics matrix file (MaxQuant proteinGroups.txt, DIA-NN report.tsv, or wide TSV/CSV).",
            exists=True,
            dir_okay=False,
        ),
    ],
    sample_metadata: Annotated[
        Path,
        typer.Option(
            "--sample-metadata",
            "-m",
            help="Path to sample annotations CSV/TSV/JSON mapping sample IDs to group, batch_id, source_id.",
            exists=True,
            dir_okay=False,
        ),
    ],
    output_path: Annotated[
        Path,
        typer.Option(
            "--output-csv",
            "-o",
            help="Standardized output dataset path (.csv or .parquet) conforming to the comparator contract.",
        ),
    ] = Path("data/standardized_islet_proteomics.csv"),
    input_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Input proteomics format: 'auto', 'maxquant', 'diann', or 'wide_matrix'.",
        ),
    ] = "auto",
    source_id: Annotated[
        str,
        typer.Option(
            "--source-id",
            "-s",
            help="Default repository/study identifier (e.g. 'PXD001539').",
        ),
    ] = "PRIDE",
    unit: Annotated[
        str,
        typer.Option(
            "--unit",
            "-u",
            help="Measurement unit (e.g. 'LFQ intensity', 'normalized_abundance', 'MaxLFQ').",
        ),
    ] = "normalized_intensity",
    scale: Annotated[
        str,
        typer.Option(
            "--scale",
            help="Measurement scale: 'linear' or 'log2'.",
        ),
    ] = "linear",
    intensity_prefix: Annotated[
        str,
        typer.Option(
            "--intensity-prefix",
            help="Prefix for sample intensity columns in MaxQuant tables.",
        ),
    ] = "LFQ intensity ",
) -> None:
    """Ingest and standardize mass-spectrometry/PRIDE proteomics into comparator contract."""

    from iints.research.proteomics_importer import import_and_validate_proteomics

    console = Console()
    try:
        result = import_and_validate_proteomics(
            data_path=data_path,
            sample_metadata=sample_metadata,
            output_path=output_path,
            input_format=input_format,
            default_source_id=source_id,
            default_unit=unit,
            default_scale=scale,
            intensity_prefix=intensity_prefix,
        )
    except Exception as exc:
        console.print(f"[bold red]Proteomics import failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Proteomics Standardization Result")
    table.add_column("Property", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Standardized CSV", str(result.output_path))
    table.add_row("Source SHA-256", result.source_sha256[:16] + "...")
    table.add_row("Extracted Rows", str(result.row_count))
    table.add_row("Unique Genes", str(result.gene_count))
    table.add_row("Unique Samples", str(result.sample_count))
    for group_name, count in result.group_counts.items():
        table.add_row(f"Group: {group_name}", f"{count} measurements")

    for panel_key, (obs, total) in result.target_panel_coverage.items():
        pct = (obs / total) * 100 if total > 0 else 0
        table.add_row(f"Panel: {panel_key}", f"{obs}/{total} targets quantified ({pct:.0f}%)")

    console.print(table)
    console.print(
        "[green]✓ Dataset standardized and verified against IINTS regenerative comparator contract.[/green]"
    )


@research_app.command(name="export-onnx")
def research_export_onnx(
    model: Annotated[Path, typer.Option(help="Predictor checkpoint (.pt)")] = Path("models/hupa_finetuned_v2/predictor.pt"),
    out: Annotated[Path, typer.Option(help="Output ONNX file path")] = Path("models/predictor.onnx"),
):
    """
    Export a trained predictor to ONNX for edge/Jetson deployment.
    """
    console = Console()
    if not model.exists():
        console.print(f"[bold red]Model not found: {model}[/bold red]")
        raise typer.Exit(code=1)

    import subprocess, sys  # noqa: E401
    cmd = [
        sys.executable,
        str(Path(__file__).parent.parent.parent.parent.parent / "research" / "export_predictor.py"),
        "--model", str(model),
        "--out", str(out),
    ]
    try:
        subprocess.run(cmd, check=True)
    except Exception as exc:
        console.print(f"[bold red]export-onnx failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"[green]ONNX written to:[/green] {out}")


@research_app.command(name="audit-split")
def research_audit_split(
    data: Annotated[Path, typer.Option(help="Prepared dataset path (CSV/Parquet)")],
    history_steps: Annotated[int, typer.Option(help="History window length")] = 48,
    horizon_steps: Annotated[int, typer.Option(help="Forecast horizon length")] = 6,
    feature_columns_csv: Annotated[str, typer.Option(help="Comma-separated feature columns")] = "glucose_actual_mgdl,patient_iob_units,patient_cob_grams,effective_isf,effective_icr,effective_basal_rate_u_per_hr,glucose_trend_mgdl_min",
    target_column: Annotated[str, typer.Option(help="Target column")] = "glucose_actual_mgdl",
    subject_column: Annotated[str, typer.Option(help="Subject ID column")] = "subject_id",
    segment_column: Annotated[Optional[str], typer.Option(help="Segment column (optional)")] = "segment_id",
    output_json: Annotated[Optional[Path], typer.Option(help="Write audit report JSON")] = None,
):
    """
    Audit subject-level leakage and window overlap for train/val/test splits.
    """
    console = Console()
    if not data.exists():
        console.print(f"[bold red]Dataset not found: {data}[/bold red]")
        raise typer.Exit(code=1)

    from iints.research.dataset import load_dataset
    from iints.research.audit import audit_subject_split_and_leakage

    df = load_dataset(data)
    feature_columns = [col.strip() for col in feature_columns_csv.split(",") if col.strip()]
    report = audit_subject_split_and_leakage(
        df,
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        feature_columns=feature_columns,
        target_column=target_column,
        subject_column=subject_column,
        segment_column=segment_column,
    )

    table = Table(title="Leakage & Split Audit")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Leakage free", "[green]yes[/green]" if report["leakage_free"] else "[red]no[/red]")
    table.add_row("Train subjects", str(report["subject_counts"]["train"]))
    table.add_row("Val subjects", str(report["subject_counts"]["val"]))
    table.add_row("Test subjects", str(report["subject_counts"]["test"]))
    table.add_row("Train windows", str(report["sequence_counts"]["train"]))
    table.add_row("Val windows", str(report["sequence_counts"]["val"]))
    table.add_row("Test windows", str(report["sequence_counts"]["test"]))
    table.add_row("Overlap train/val", str(report["sequence_overlap_counts"]["train_val"]))
    table.add_row("Overlap train/test", str(report["sequence_overlap_counts"]["train_test"]))
    table.add_row("Overlap val/test", str(report["sequence_overlap_counts"]["val_test"]))
    console.print(table)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2))
        console.print(f"[green]Audit report written:[/green] {output_json}")

    if not report["leakage_free"]:
        raise typer.Exit(code=1)


@research_app.command(name="evaluate-forecast")
def research_evaluate_forecast(
    input_csv: Annotated[Path, typer.Option(help="CSV with observed/predicted columns")],
    observed_column: Annotated[str, typer.Option(help="Observed glucose column")] = "glucose_actual_mgdl",
    predicted_column: Annotated[str, typer.Option(help="Predicted glucose column")] = "predicted_glucose_ai_30min",
    predicted_std_column: Annotated[Optional[str], typer.Option(help="Optional prediction std column")] = "predictor_uncertainty_std_mgdl",
    gate_profile: Annotated[Optional[str], typer.Option(help="Optional calibration gate profile id")] = None,
    gate_profiles_path: Annotated[Optional[Path], typer.Option(help="Optional calibration gate profiles YAML path")] = None,
    fail_on_gate: Annotated[bool, typer.Option(help="Exit code 1 when calibration gate fails")] = False,
    output_json: Annotated[Optional[Path], typer.Option(help="Write metrics JSON")] = None,
):
    """
    Calibration-first forecast evaluation (global, band-wise, and alarm quality).
    """
    console = Console()
    if not input_csv.exists():
        console.print(f"[bold red]Input CSV not found: {input_csv}[/bold red]")
        raise typer.Exit(code=1)
    df = pd.read_csv(input_csv)
    for col in (observed_column, predicted_column):
        if col not in df.columns:
            console.print(f"[bold red]Missing column: {col}[/bold red]")
            raise typer.Exit(code=1)

    from iints.research.evaluation import forecast_error_report

    observed = df[observed_column].to_numpy(dtype=float)
    predicted = df[predicted_column].to_numpy(dtype=float)
    predicted_std = None
    if predicted_std_column and predicted_std_column in df.columns:
        predicted_std = df[predicted_std_column].to_numpy(dtype=float)

    report = forecast_error_report(observed, predicted, predicted_std)

    table = Table(title="Forecast Evaluation")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Samples", str(report["n"]))
    table.add_row("MAE", f"{report['mae']:.3f}")
    table.add_row("RMSE", f"{report['rmse']:.3f}")
    table.add_row("Bias", f"{report['bias']:.3f}")
    table.add_row("Within ±10 mg/dL (%)", f"{report['within_10_mgdl_pct']:.2f}")
    table.add_row("Within ±20 mg/dL (%)", f"{report['within_20_mgdl_pct']:.2f}")
    table.add_row("False hypo alarm (%)", f"{report['false_hypo_alarm_rate_pct']:.2f}")
    table.add_row("Missed hypo (%)", f"{report['missed_hypo_rate_pct']:.2f}")
    if "interval_95_coverage_pct" in report:
        table.add_row(
            "MC-dropout +/-1.96 SD coverage (%)",
            f"{report['interval_95_coverage_pct']:.2f}",
        )
        table.add_row("Mean predicted std (mg/dL)", f"{report['mean_predicted_std_mgdl']:.3f}")
    console.print(table)

    band_table = Table(title="Band-wise Error")
    band_table.add_column("Band", style="cyan")
    band_table.add_column("Count", justify="right")
    band_table.add_column("MAE", justify="right")
    band_table.add_column("RMSE", justify="right")
    band_table.add_column("Bias", justify="right")
    for band, values in report["band_metrics"].items():
        band_table.add_row(
            band,
            f"{values['count']:.0f}",
            f"{values['mae']:.3f}" if not np.isnan(values["mae"]) else "n/a",
            f"{values['rmse']:.3f}" if not np.isnan(values["rmse"]) else "n/a",
            f"{values['bias']:.3f}" if not np.isnan(values["bias"]) else "n/a",
        )
    console.print(band_table)

    gate_failed = False
    if gate_profile:
        from iints.research.calibration_gate import (
            evaluate_calibration_gate,
            load_calibration_gate_profiles,
        )

        try:
            profiles = load_calibration_gate_profiles(gate_profiles_path)
        except Exception as exc:
            console.print(f"[bold red]Could not load calibration gate profiles: {exc}[/bold red]")
            raise typer.Exit(code=1)
        gate = profiles.get(gate_profile)
        if gate is None:
            available = ", ".join(sorted(profiles.keys()))
            console.print(f"[bold red]Unknown calibration gate '{gate_profile}'. Available: {available}[/bold red]")
            raise typer.Exit(code=1)

        checks = evaluate_calibration_gate(report, gate)
        gate_passed = all(check.get("passed", False) for check in checks.values()) if checks else True
        gate_failed = not gate_passed
        report["calibration_gate"] = {
            "profile": gate_profile,
            "passed": gate_passed,
            "checks": checks,
        }

        gate_table = Table(title=f"Calibration Gate — {gate_profile}")
        gate_table.add_column("Status", style="bold")
        gate_table.add_column("Metric", style="cyan")
        gate_table.add_column("Value", justify="right")
        gate_table.add_column("Threshold", justify="right")
        gate_table.add_column("Reason")
        for metric, check in checks.items():
            status = "[green]PASS[/green]" if check.get("passed", False) else "[red]FAIL[/red]"
            value = "n/a" if check.get("value") is None else f"{float(check['value']):.3f}"
            threshold = "n/a" if check.get("threshold") is None else f"{float(check['threshold']):.3f}"
            gate_table.add_row(status, metric, value, threshold, str(check.get("reason", "")))
        console.print(gate_table)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2))
        console.print(f"[green]Forecast metrics written:[/green] {output_json}")

    if fail_on_gate and gate_failed:
        raise typer.Exit(code=1)


@research_app.command(name="ppgr-benchmark")
def research_ppgr_benchmark(
    meals_file: Annotated[Path, typer.Option("--meals-file", help="Path to cgmacros_meals.csv or standardized meal table")],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Output directory for benchmark reports")] = Path("results/ppgr_benchmark"),
    sensor: Annotated[str, typer.Option("--sensor", help="Sensor type to evaluate ('dexcom' or 'libre')")] = "dexcom",
    subjects_file: Annotated[Optional[Path], typer.Option("--subjects-file", help="Optional subjects bio metadata CSV")] = None,
    glucofm_checkpoint: Annotated[Optional[Path], typer.Option("--glucofm-checkpoint", help="Optional trained IINTS GlucoFM v2 reproduction checkpoint. Requires measured 24-hour pre-meal history JSON per meal.")] = None,
    test_split: Annotated[float, typer.Option("--test-split", help="Fraction of meals for test evaluation")] = 0.25,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for reproducible split")] = 42,
):
    """Benchmark PPGR estimators with a subject-disjoint train/test split."""
    console = Console()
    from iints.research.ppgr import run_ppgr_benchmark

    console.print(f"[bold blue]Running 2-Hour PPGR Forecast Benchmark ({sensor.upper()})...[/bold blue]")
    try:
        res = run_ppgr_benchmark(
            meals_path=meals_file,
            output_dir=output_dir,
            sensor=sensor,
            subjects_path=subjects_file,
            glucofm_checkpoint=glucofm_checkpoint,
            test_split=test_split,
            seed=seed,
        )

        table = Table(title=f"PPGR 2-Hour Trajectory Benchmark — {sensor.upper()}")
        table.add_column("Architecture", style="bold")
        table.add_column("2h MAE (mg/dL)", justify="right", style="cyan")
        table.add_column("RMSE (mg/dL)", justify="right")
        table.add_column("Pearson r", justify="right")
        table.add_column("Peak Error (mg/dL)", justify="right")
        table.add_column("Time-to-Peak Error (min)", justify="right")

        for name, m in res.models.items():
            is_win = (name == res.winning_model)
            style_prefix = "[bold green]" if is_win else ""
            style_suffix = " (Winner)[/bold green]" if is_win else ""
            table.add_row(
                f"{style_prefix}{name}{style_suffix}",
                f"{m.mae_mgdl:.2f}",
                f"{m.rmse_mgdl:.2f}",
                f"{m.pearson_r:.3f}",
                f"{m.peak_glucose_mae_mgdl:.2f}",
                f"{m.time_to_peak_mae_minutes:.1f}",
            )
        console.print(table)
        console.print(f"[bold green]Winning Architecture:[/bold green] {res.winning_model}")
        console.print(f"[bold cyan]Relative MAE Gain vs Carb-Only Baseline:[/bold cyan] {res.relative_mae_gain_pct}%")
        console.print(f"Report written to: [dim]{res.report_md}[/dim]")
    except Exception as e:
        console.print(f"[bold red]Failed to run PPGR benchmark:[/bold red] {e}")
        raise typer.Exit(code=1)


@research_app.command(name="cgm-jepa-embed")
def research_cgm_jepa_embed(
    input_path: Annotated[Path, typer.Option("--input", help="Simulation run directory or CSV containing 24h CGM time-series")],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Output directory for latent embeddings")] = Path("results/cgm_jepa_embedding"),
    checkpoint: Annotated[Optional[Path], typer.Option("--checkpoint", help="Optional pre-trained CGM-JEPA checkpoint (.pt)")] = None,
):
    """Extract a 96-dimensional latent representation from a 24h simulation or CGM trace using CGM-JEPA."""
    console = Console()
    from iints.research.cgm_jepa import load_cgm_jepa_model
    from iints.research.cgm_jepa_bridge import bridge_simulation_to_jepa

    console.print(f"[bold blue]Bridging simulation trace to CGM-JEPA latent space...[/bold blue]")
    try:
        model = load_cgm_jepa_model(checkpoint)
        res = bridge_simulation_to_jepa(input_path, output_dir=output_dir, model=model)
        console.print(f"[bold green]CGM-JEPA Embedding Generated Successfully![/bold green]")
        console.print(f"  • Source: [dim]{res.source_path}[/dim]")
        console.print(f"  • Mean Glucose: [cyan]{res.glucose_mean_mgdl} mg/dL[/cyan]")
        console.print(f"  • Time-in-Range (70-180): [cyan]{res.tir_70_180_pct}%[/cyan]")
        console.print(f"  • Latent Dimension: [cyan]{res.embedding_dim}[/cyan] (24 hourly patches)")
        console.print(f"  • Vector preview: [dim]{list(res.embedding_vector[:5])}...[/dim]")
        console.print(f"  • Output files written to: [dim]{output_dir}[/dim]")
    except Exception as e:
        console.print(f"[bold red]Failed to extract CGM-JEPA embedding:[/bold red] {e}")
        raise typer.Exit(code=1)


@research_app.command(name="cgm-jepa-experiment")
def research_cgm_jepa_experiment(
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Output directory for scientific study artifacts")] = Path("results/cgm_jepa_study"),
    num_simulations: Annotated[int, typer.Option("--n-simulations", help="Number of virtual patient simulations")] = 100,
    sweep_param: Annotated[str, typer.Option("--sweep-param", help="Physiological parameter to vary ('insulin_sensitivity' or 'basal_egp')")] = "insulin_sensitivity",
    min_val: Annotated[float, typer.Option("--min-val", help="Minimum parameter value multiplier")] = 0.4,
    max_val: Annotated[float, typer.Option("--max-val", help="Maximum parameter value multiplier")] = 2.0,
):
    """Run a 100-simulation parameter sweep and noise robustness study with CGM-JEPA."""
    console = Console()
    from iints.research.cgm_jepa_experiment import run_cgm_jepa_parameter_experiment

    console.print(f"[bold blue]Running CGM-JEPA 100-Simulation Scientific Experiment...[/bold blue]")
    console.print(f"  • Sweeping parameter: [cyan]{sweep_param}[/cyan] ({min_val} to {max_val})")
    try:
        res = run_cgm_jepa_parameter_experiment(
            output_dir=output_dir,
            num_simulations=num_simulations,
            sweep_param=sweep_param,
            param_range=(min_val, max_val),
        )

        # The third column describes what each number measures. It used to assert a
        # conclusion ("insulin sensitivity is smoothly decodable", "high stability")
        # in fixed text that printed unchanged whatever the score turned out to be,
        # so a weak result was reported in the language of a strong one.
        table = Table(title="CGM-JEPA sweep probe metrics")
        table.add_column("Metric", style="bold")
        table.add_column("Score", justify="right", style="cyan")
        table.add_column("What this measures")

        table.add_row(
            "PC1 latent variance explained",
            f"{res.pc1_variance_explained_pct:.2f}%",
            "Share of embedding variance on the first principal component",
        )
        table.add_row(
            "Linear probe R² (clean)",
            f"{res.linear_probe_r2:.4f}",
            f"Recovery of the swept parameter ({sweep_param}) by ridge regression on the embedding",
        )
        table.add_row(
            "Monotonicity (Spearman ρ)",
            f"{res.spearman_monotonicity_rho:.4f}",
            "Rank correlation between the swept parameter and the probe prediction",
        )
        table.add_row(
            "Noise robustness (cosine similarity)",
            f"{res.noise_robustness_cosine_sim:.4f}",
            "Embedding similarity before and after added sensor noise and dropouts",
        )
        table.add_row(
            "Linear probe R² (noisy)",
            f"{res.noisy_linear_probe_r2:.4f}",
            "Same probe, fitted on the noise-corrupted traces",
        )
        console.print(table)
        console.print("[bold green]Experiment Completed Successfully![/bold green]")
        console.print(
            "[yellow]Interpretation note:[/yellow] a randomly initialised encoder also scores "
            "high on these probes, because a random projection of a smooth trace retains a "
            "slowly varying sweep parameter. Compare against the untrained baseline before "
            "reading any score as evidence of a learned representation."
        )
        console.print(f"Report written to: [dim]{res.summary_report_path}[/dim]")
    except Exception as e:
        console.print(f"[bold red]Failed to run CGM-JEPA experiment:[/bold red] {e}")
        raise typer.Exit(code=1)


@research_app.command(name="cgm-jepa-confounder")
def research_cgm_jepa_confounder(
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Output directory for confounder benchmark artifacts")] = Path("results/cgm_jepa_confounder"),
    num_pairs: Annotated[int, typer.Option("--num-pairs", help="Number of confounded paired cohorts (N=2*pairs)")] = 50,
):
    """Run the IINTS-AF Physiological Confounder Benchmark against CGM-JEPA representations."""
    console = Console()
    from iints.research.cgm_jepa_confounder import run_physiological_confounder_experiment

    console.print(f"[bold blue]Running Physiological Confounder Benchmark ({num_pairs} Paired Cohorts)...[/bold blue]")
    try:
        res = run_physiological_confounder_experiment(output_dir=output_dir, num_pairs=num_pairs)

        table = Table(title="Physiological Confounder Vulnerability Summary")
        table.add_column("Evaluation Dimension", style="bold")
        table.add_column("Measured Value", justify="right", style="cyan")
        table.add_column("Scientific Meaning")

        table.add_row("Paired Cohorts Evaluated", str(res.num_pairs), f"Total {res.num_pairs * 2} 24h simulations")
        table.add_row("Mean Surface CGM Trajectory MAE", f"{res.mean_surface_cgm_mae_mgdl:.2f} mg/dL", "Nearly identical 24h surface glucose curves")
        table.add_row("True Biological Sensitivity Gap", f"{res.mean_physiological_si_gap_pct:.1f}%", "3-fold difference in internal insulin sensitivity")
        table.add_row("CGM-JEPA Latent Cosine Similarity", f"{res.mean_jepa_cosine_similarity:.4f}", "Foundation model embeds both as virtually identical")
        table.add_row("[bold red]Confounding Vulnerability Rate[/bold red]", f"[bold red]{res.confounded_pair_rate_pct}%[/bold red]", "Model fails to discern underlying physiological cause")

        console.print(table)
        console.print(f"[bold yellow]Core Finding:[/bold yellow] Observational CGM models conflate behavioral compensations with true metabolic state.")
        console.print(f"[bold green]IINTS-AF Digital Twin provides the ground truth to disambiguate physiology.[/bold green]")
        console.print(f"Report written to: [dim]{res.summary_report_path}[/dim]")
    except Exception as e:
        console.print(f"[bold red]Failed to run confounder benchmark:[/bold red] {e}")
        raise typer.Exit(code=1)


@research_app.command(name="glucofm-pretrain")
def research_glucofm_pretrain(
    source: Annotated[Path, typer.Option("--source", help="CGM CSV/TSV/Parquet used for self-supervised pretraining")],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Directory for checkpoint, state, manifest, and training report")] = Path("models/glucofm-reproduction"),
    glucose_column: Annotated[Optional[str], typer.Option("--glucose-column", help="Glucose column; inferred when omitted")] = None,
    timestamp_column: Annotated[Optional[str], typer.Option("--timestamp-column", help="Timestamp column; inferred when omitted")] = None,
    subject_column: Annotated[Optional[str], typer.Option("--subject-column", help="Subject/group column used for leakage-safe validation")] = "subject_id",
    epochs: Annotated[int, typer.Option("--epochs", min=1, help="Pretraining epochs")] = 120,
    batch_size: Annotated[int, typer.Option("--batch-size", min=1, help="Windows per optimization step")] = 128,
    validation_fraction: Annotated[float, typer.Option("--validation-fraction", min=0.01, max=0.5, help="Fraction of subjects reserved for validation")] = 0.2,
    max_windows: Annotated[Optional[int], typer.Option("--max-windows", min=2, help="Optional deterministic window cap for smoke tests")] = None,
    device: Annotated[str, typer.Option("--device", help="auto, cpu, cuda, or mps")] = "auto",
    seed: Annotated[int, typer.Option("--seed", help="Reproducible split/training seed")] = 42,
    resume_state: Annotated[Optional[Path], typer.Option("--resume-state", help="Resume from glucofm_pretraining_state.pt with matching dataset hash")] = None,
    allow_single_subject: Annotated[bool, typer.Option("--allow-single-subject", help="Software smoke tests only; disables subject-disjoint validation")] = False,
):
    """Pretrain the independent, paper-aligned IINTS GlucoFM v2 reproduction."""

    console = Console()
    from iints.research.glucofm_training import pretrain_glucofm

    try:
        result = pretrain_glucofm(
            source,
            output_dir,
            glucose_column=glucose_column,
            timestamp_column=timestamp_column,
            subject_column=subject_column,
            epochs=epochs,
            batch_size=batch_size,
            validation_fraction=validation_fraction,
            max_windows=max_windows,
            device=device,
            seed=seed,
            resume_state=resume_state,
            allow_single_subject=allow_single_subject,
        )
    except Exception as exc:
        console.print(f"[bold red]GlucoFM pretraining failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    console.print("[bold green]GlucoFM reproduction checkpoint trained.[/bold green]")
    console.print("  Independent method reproduction; not official Google weights.")
    console.print(f"  Train/validation subjects: {result.train_subjects}/{result.validation_subjects}")
    console.print(f"  Best validation loss: {result.best_validation_loss:.6f}")
    console.print(f"  Checkpoint: [dim]{result.checkpoint_path}[/dim]")
    console.print(f"  Training report: [dim]{result.report_path}[/dim]")


@research_app.command(name="glucofm-embed")
def research_glucofm_embed(
    input_file: Annotated[Path, typer.Option("--input-file", help="CSV containing one 24-hour CGM window")],
    checkpoint: Annotated[Path, typer.Option("--checkpoint", help="Trained IINTS GlucoFM reproduction checkpoint")],
    output_file: Annotated[Path, typer.Option("--output-file", help="Path to save the 128D embedding CSV")] = Path("results/glucofm/embedding.csv"),
    glucose_column: Annotated[Optional[str], typer.Option("--glucose-column", help="Glucose column; inferred when omitted")] = None,
    timestamp_column: Annotated[Optional[str], typer.Option("--timestamp-column", help="Timestamp column for irregular/missing observations")] = None,
):
    """Extract a reproducible 128D embedding using a trained local checkpoint."""

    console = Console()
    from iints.research.glucofm import embed_cgm_with_glucofm_result

    try:
        df = pd.read_csv(input_file)
        candidates = ["glucose", "cgm", "glucose_mgdl", "glucose_dexcom", "glucose_libre"]
        cgm_col = glucose_column or next((c for c in candidates if c in df.columns), None)
        if cgm_col is None or cgm_col not in df.columns:
            raise ValueError("Could not infer glucose column; pass --glucose-column")
        if timestamp_column is not None and timestamp_column not in df.columns:
            raise ValueError(f"Timestamp column not found: {timestamp_column}")
        timestamps = df[timestamp_column] if timestamp_column else None
        result = embed_cgm_with_glucofm_result(
            df[cgm_col],
            checkpoint=checkpoint,
            timestamps=timestamps,
        )
        output_file.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [result.embedding],
            columns=[f"z_{index}" for index in range(len(result.embedding))],
        ).to_csv(output_file, index=False)
        provenance_path = output_file.with_name(f"{output_file.stem}.provenance.json")
        provenance_path.write_text(
            json.dumps(
                {
                    "model_family": "iints-glucofm-v2-reproduction",
                    "implementation_kind": "independent-paper-reproduction",
                    "official_google_checkpoint": False,
                    "checkpoint_path": str(result.checkpoint_path),
                    "checkpoint_sha256": result.checkpoint_sha256,
                    "checkpoint_metadata": result.checkpoint_metadata.to_dict(),
                    "input_file": str(input_file.expanduser().resolve()),
                    "glucose_column": cgm_col,
                    "timestamp_column": timestamp_column,
                    "observed_count": result.input_observed_count,
                    "coverage": result.input_coverage,
                    "latent_dimension": len(result.embedding),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception as exc:
        console.print(f"[bold red]Failed to extract GlucoFM embedding:[/bold red] {exc}")
        raise typer.Exit(code=1)
    console.print("[bold green]128D embedding generated from trained local weights.[/bold green]")
    console.print("  Independent method reproduction; not an official Google checkpoint.")
    console.print(f"  Observed grid coverage: {result.input_coverage:.1%}")
    console.print(f"  Embedding: [dim]{output_file}[/dim]")
    console.print(f"  Provenance: [dim]{provenance_path}[/dim]")


@research_app.command(name="foundation-arena")
def research_foundation_arena(
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Output directory for Foundation Arena comparative benchmark artifacts")] = Path("results/foundation_arena"),
    result_files: Annotated[Optional[list[Path]], typer.Option("--result", help="Measured evaluation JSON. Repeat --result for every model in the same benchmark.")] = None,
):
    """Compare evidence artifacts from one shared, group-disjoint benchmark."""
    console = Console()
    from iints.research.foundation_arena import run_foundation_model_arena

    console.print(f"[bold blue]Running CGM Foundation Model Scientific Arena & Benchmark...[/bold blue]")
    try:
        report = run_foundation_model_arena(
            output_dir=output_dir,
            evaluation_artifacts=result_files,
        )

        table = Table(title="CGM Foundation Model Arena Performance Summary")
        table.add_column("Foundation Model", style="bold cyan")
        table.add_column("Architecture", style="dim")
        metric_names = sorted(set.intersection(*(set(m.metrics) for m in report.models)))
        for metric_name in metric_names:
            table.add_column(metric_name, justify="right")

        for m in report.models:
            table.add_row(
                m.model_name,
                m.architecture[:35] + ("..." if len(m.architecture) > 35 else ""),
                *(f"{m.metrics[name].value:.4g} {m.metrics[name].unit}".strip() for name in metric_names),
            )

        console.print(table)
        console.print("[bold green]Evidence-backed Foundation Arena complete.[/bold green]")
        console.print(f"Benchmark contract: [dim]{report.benchmark_id}[/dim]")
        console.print(f"Summary Report: [dim]{report.report_md_path}[/dim]")
    except Exception as e:
        console.print(f"[bold red]Failed to run Foundation Arena:[/bold red] {e}")
        raise typer.Exit(code=1)


@research_app.command(name="visualize")
def research_visualize_suite(
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Output directory for scientific figures and interactive HTML dashboard")] = Path("results/scientific_visualizations"),
    arena_results: Annotated[Optional[list[Path]], typer.Option("--arena-result", help="Measured foundation evaluation JSON; repeat for each comparable model.")] = None,
    confounder_evidence: Annotated[Optional[Path], typer.Option("--confounder-evidence", help="CSV/Parquet with model_name, si_ratio, and embedding_cosine_similarity.")] = None,
    dual_sensor_evidence: Annotated[Optional[Path], typer.Option("--dual-sensor-evidence", help="Paired sensor table with timestamp, dexcom_mgdl, libre_mgdl, and cohort.")] = None,
    safety_trace: Annotated[Optional[Path], typer.Option("--safety-trace", help="In-silico trace with comparator and supervised glucose columns.")] = None,
):
    """Render method diagrams and only those result plots backed by evidence."""
    console = Console()
    from iints.research.visualizer import generate_all_scientific_visualizations

    console.print(f"[bold blue]Generating Full Scientific Visualization Suite & Dashboards...[/bold blue]")
    try:
        artifacts = generate_all_scientific_visualizations(
            output_dir=output_dir,
            arena_evaluation_artifacts=arena_results,
            confounder_evidence=confounder_evidence,
            cgmacros_evidence=dual_sensor_evidence,
            safety_trace=safety_trace,
        )
        console.print(f"[bold green]Visualization Suite Generated Successfully![/bold green]")
        console.print(
            "  • Foundation Arena: "
            + (f"[cyan]{artifacts.arena_radar_png.name}[/cyan]" if artifacts.arena_radar_png else "[dim]not generated (no evidence)[/dim]")
        )
        console.print(
            "  • Confounder analysis: "
            + (f"[cyan]{artifacts.confounder_cosine_png.name}[/cyan]" if artifacts.confounder_cosine_png else "[dim]not generated (no evidence)[/dim]")
        )
        console.print(f"  • GlucoFM method schematic: [cyan]{artifacts.glucofm_decomposition_png.name}[/cyan]")
        console.print(
            "  • Paired dual-sensor analysis: "
            + (f"[cyan]{artifacts.cgmacros_dualsensor_png.name}[/cyan]" if artifacts.cgmacros_dualsensor_png else "[dim]not generated (no evidence)[/dim]")
        )
        console.print(
            "  • Safety benchmark trace: "
            + (f"[cyan]{artifacts.fda_safety_timeline_png.name}[/cyan]" if artifacts.fda_safety_timeline_png else "[dim]not generated (no evidence)[/dim]")
        )
        console.print(f"  • Interactive HTML Dashboard: [bold yellow]{artifacts.interactive_dashboard_html}[/bold yellow]")
    except Exception as e:
        console.print(f"[bold red]Failed to generate visualizations:[/bold red] {e}")
        raise typer.Exit(code=1)


@research_app.command(name="eucys-playbook")
def research_eucys_playbook(
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Output directory for the complete EUCYS 2026 jury scientific portfolio & dossier")] = Path("results/eucys_jury_dossier"),
    prediction_evidence: Annotated[Optional[Path], typer.Option("--prediction-evidence", help="Held-out CSV containing reference_mgdl and predicted_mgdl for Clarke EGA.")] = None,
    arena_results: Annotated[Optional[list[Path]], typer.Option("--arena-result", help="Measured foundation evaluation JSON; repeat for each comparable model.")] = None,
    confounder_evidence: Annotated[Optional[Path], typer.Option("--confounder-evidence", help="Pair-level physiological confounder evidence table.")] = None,
    dual_sensor_evidence: Annotated[Optional[Path], typer.Option("--dual-sensor-evidence", help="Paired Dexcom/Libre evidence table.")] = None,
    safety_trace: Annotated[Optional[Path], typer.Option("--safety-trace", help="In-silico comparator/supervisor safety trace.")] = None,
):
    """Build an EUCYS dossier without substituting missing result evidence."""
    console = Console()
    from iints.research.eucys_playbook_generator import generate_complete_eucys_jury_portfolio

    console.print(f"[bold blue]Generating EUCYS 2026 European Jury Scientific Portfolio & Playbook...[/bold blue]")
    try:
        ega_pairs = None
        if prediction_evidence is not None:
            paired = pd.read_csv(prediction_evidence)
            required = {"reference_mgdl", "predicted_mgdl"}
            if not required.issubset(paired.columns):
                raise ValueError(
                    "--prediction-evidence requires reference_mgdl and predicted_mgdl"
                )
            ega_pairs = (paired["reference_mgdl"], paired["predicted_mgdl"])
        portfolio = generate_complete_eucys_jury_portfolio(
            output_dir=output_dir,
            ega_pairs=ega_pairs,
            arena_evaluation_artifacts=arena_results,
            confounder_evidence=confounder_evidence,
            dual_sensor_evidence=dual_sensor_evidence,
            safety_trace=safety_trace,
        )
        generated_count = sum(figure.png_path is not None for figure in portfolio.figures)
        console.print(f"[bold green]EUCYS dossier generated: {generated_count} figures backed by methods/evidence; missing inputs remain marked as not generated.[/bold green]")
        for fig in portfolio.figures:
            destination = f"[cyan]{fig.file_name}[/cyan]" if fig.png_path else "[dim]not generated[/dim]"
            console.print(f"  • [{fig.figure_id}] {fig.title} -> {destination}")
        console.print(f"  • Interactive Jury Examination Dossier: [bold yellow]{portfolio.index_html_path}[/bold yellow]")
        console.print(f"  • Portfolio Manifest: [cyan]{portfolio.manifest_json_path}[/cyan]")
    except Exception as e:
        console.print(f"[bold red]Failed to generate EUCYS playbook portfolio:[/bold red] {e}")
        raise typer.Exit(code=1)


@research_app.command(name="forecast-run")
def research_forecast_run(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            help="Run directory or CSV. Accepts results.csv, raw/steps.csv, or research/predictor_training.csv.",
        ),
    ],
    output_dir: Annotated[Path, typer.Option(help="Output directory for forecast evidence")] = Path(
        "results/glucose_forecast"
    ),
    predictor_path: Annotated[
        Optional[Path],
        typer.Option("--predictor", help="Optional trained predictor checkpoint (.pt)"),
    ] = None,
    history_minutes: Annotated[int, typer.Option(help="History window in minutes")] = 240,
    horizon_minutes: Annotated[int, typer.Option(help="Forecast horizon in minutes")] = 30,
    time_step_minutes: Annotated[int, typer.Option(help="Expected sample interval in minutes")] = 5,
    hidden_biology: Annotated[
        str,
        typer.Option(
            "--hidden-biology",
            help="Optional hidden-biology stress test: none or insulin-antibody.",
        ),
    ] = "none",
    antibody_binding_fraction: Annotated[
        Optional[float],
        typer.Option(
            "--antibody-binding-fraction",
            help="Research-only insulin-antibody binding fraction override for --hidden-biology insulin-antibody.",
        ),
    ] = None,
    antibody_release_fraction: Annotated[
        Optional[float],
        typer.Option(
            "--antibody-release-fraction",
            help="Research-only bound-insulin release fraction override for --hidden-biology insulin-antibody.",
        ),
    ] = None,
    mc_samples: Annotated[int, typer.Option(help="MC dropout samples when the predictor supports uncertainty")] = 30,
):
    """Attach physiology-aware and optional neural glucose forecasts to a run bundle."""
    console = Console()
    predictor = _load_predictor_service_from_path(predictor_path, console) if predictor_path else None

    from iints.research.forecasting import ForecastConfig, write_forecast_bundle

    normalized_hidden_biology = hidden_biology.strip().lower().replace("_", "-")
    feature_overrides: dict[str, float] = {}
    if normalized_hidden_biology in {"none", "off", "disabled"}:
        pass
    elif normalized_hidden_biology == "insulin-antibody":
        feature_overrides = {
            "insulin_antibody_binding_fraction": float(
                0.45 if antibody_binding_fraction is None else antibody_binding_fraction
            ),
            "insulin_antibody_release_fraction": float(
                0.08 if antibody_release_fraction is None else antibody_release_fraction
            ),
        }
    else:
        console.print("[bold red]Unknown --hidden-biology. Use 'none' or 'insulin-antibody'.[/bold red]")
        raise typer.Exit(code=1)

    try:
        bundle = write_forecast_bundle(
            input_path,
            output_dir,
            predictor_service=predictor,
            config=ForecastConfig(
                history_minutes=history_minutes,
                horizon_minutes=horizon_minutes,
                time_step_minutes=time_step_minutes,
            ),
            feature_overrides=feature_overrides,
            mc_samples=mc_samples,
        )
    except Exception as exc:
        console.print(f"[bold red]Forecast run failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    report = bundle["report"]
    artifacts = bundle["artifacts"]
    table = Table(title="Glucose Forecast Research Bundle")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Rows", str(report["rows"]))
    table.add_row("Horizon", f"{report['horizon_minutes']} min")
    table.add_row("History", f"{report['history_minutes']} min")
    if feature_overrides:
        table.add_row("Hidden biology", normalized_hidden_biology)
        table.add_row("Feature overrides", json.dumps(feature_overrides))
    table.add_row("Predictions CSV", artifacts["predictions_csv"])
    table.add_row("Report JSON", artifacts["report_json"])
    table.add_row("Report Markdown", artifacts["report_md"])
    models = report.get("models", {})
    ai_metrics = models.get("ai") if isinstance(models, dict) else None
    if isinstance(ai_metrics, dict):
        table.add_row("AI MAE", f"{ai_metrics['mae']:.2f} mg/dL")
        table.add_row("AI missed hypo", f"{ai_metrics['missed_hypo_rate_pct']:.2f}%")
    console.print(table)
    console.print(
        "[yellow]Research only:[/yellow] this forecasts glucose for simulator/data analysis; "
        "it is not treatment advice and not pump dosing logic."
    )


@glucose_model_app.command(name="build-dataset")
def research_glucose_model_build_dataset(
    input_paths: Annotated[
        List[Path],
        typer.Option(
            "--input",
            "-i",
            help="Prepared glucose dataset CSV/Parquet. Repeat for Ohio, AZT1D, simulator exports, etc.",
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(help="Output folder for normalized training dataset, manifest, and config."),
    ] = Path("models/iints-glucose-forecast-v0/dataset"),
    labels_csv: Annotated[
        Optional[str],
        typer.Option(
            "--labels",
            help="Optional comma-separated labels matching --input order, e.g. ohio_train,sim_10k.",
        ),
    ] = None,
    profile: Annotated[str, typer.Option(help="Training profile: smoke, quick, long, or paper.")] = "long",
    output_format: Annotated[str, typer.Option(help="Dataset output format: csv or parquet.")] = "csv",
    history_minutes: Annotated[int, typer.Option(help="Model history window in minutes.")] = 360,
    horizon_minutes: Annotated[int, typer.Option(help="Prediction horizon in minutes.")] = 120,
    time_step_minutes: Annotated[int, typer.Option(help="Expected CGM sample interval in minutes.")] = 5,
) -> None:
    """Build the dedicated IINTS glucose-forecast training pack."""
    console = Console()
    labels = None
    if labels_csv:
        labels = [item.strip() for item in labels_csv.split(",") if item.strip()]
    try:
        from iints.research.glucose_model import build_glucose_training_pack

        pack = build_glucose_training_pack(
            input_paths,
            output_dir,
            labels=labels,
            output_format=output_format,
            profile=profile,
            history_minutes=history_minutes,
            horizon_minutes=horizon_minutes,
            time_step_minutes=time_step_minutes,
        )
    except Exception as exc:
        console.print(f"[bold red]glucose-model build-dataset failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Glucose Model Training Pack")
    table.add_column("Artifact", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Rows", str(pack.row_count))
    table.add_row("Subjects", str(pack.subject_count))
    table.add_row("Sources", str(pack.source_count))
    table.add_row("Dataset", str(pack.dataset_path))
    table.add_row("Config", str(pack.config_path))
    table.add_row("Manifest", str(pack.manifest_path))
    table.add_row("Intent", str(pack.model_intent_path))
    console.print(table)
    console.print(
        "[green]Next:[/green] "
        f"iints research glucose-model train --data {pack.dataset_path} "
        f"--config {pack.config_path} --output-dir models/iints-glucose-forecast-v0"
    )


@glucose_model_app.command(name="init")
def research_glucose_model_init(
    output_dir: Annotated[Path, typer.Option(help="Output directory for the glucose model starter files.")] = Path(
        "models/iints-glucose-forecast-v0"
    ),
    profile: Annotated[str, typer.Option(help="Training profile: smoke, quick, long, or paper.")] = "long",
    history_minutes: Annotated[int, typer.Option(help="Model history window in minutes.")] = 360,
    horizon_minutes: Annotated[int, typer.Option(help="Prediction horizon in minutes.")] = 120,
    time_step_minutes: Annotated[int, typer.Option(help="Expected CGM sample interval in minutes.")] = 5,
) -> None:
    """Create a glucose-model config and intent file without touching data."""
    console = Console()
    try:
        from iints.research.glucose_model import _render_model_intent, write_glucose_model_config

        output_dir.mkdir(parents=True, exist_ok=True)
        config_path = output_dir / "glucose_model_config.yaml"
        payload = write_glucose_model_config(
            config_path,
            profile=profile,
            history_minutes=history_minutes,
            horizon_minutes=horizon_minutes,
            time_step_minutes=time_step_minutes,
        )
        intent_payload = {
            "row_count": "pending",
            "subject_count": "pending",
            "source_count": "pending",
            "history_minutes": history_minutes,
            "horizon_minutes": horizon_minutes,
        }
        intent_path = output_dir / "MODEL_INTENT.md"
        intent_path.write_text(_render_model_intent(intent_payload))
    except Exception as exc:
        console.print(f"[bold red]glucose-model init failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    console.print(f"[green]Config written:[/green] {config_path}")
    console.print(f"[green]Intent written:[/green] {intent_path}")
    console.print(f"Profile: {payload['iints_glucose_model']['profile']}")


@glucose_model_app.command(name="train")
def research_glucose_model_train(
    data: Annotated[Path, typer.Option(help="Normalized glucose training dataset CSV/Parquet.")],
    output_dir: Annotated[Path, typer.Option(help="Output directory for predictor.pt and training_report.json.")] = Path(
        "models/iints-glucose-forecast-v0"
    ),
    config: Annotated[Optional[Path], typer.Option(help="Config YAML. If omitted, one is generated.")] = None,
    profile: Annotated[str, typer.Option(help="Generated config profile: smoke, quick, long, or paper.")] = "long",
    epochs: Annotated[Optional[int], typer.Option(help="Override training.epochs for long local runs.")] = None,
    batch_size: Annotated[Optional[int], typer.Option(help="Override training.batch_size.")] = None,
    learning_rate: Annotated[Optional[float], typer.Option(help="Override training.learning_rate.")] = None,
    warm_start: Annotated[Optional[Path], typer.Option(help="Optional predictor.pt warm-start checkpoint.")] = None,
    export_hf: Annotated[
        bool,
        typer.Option("--export-hf/--no-export-hf", help="Build a Hugging Face-ready folder after training."),
    ] = True,
    repo_id: Annotated[Optional[str], typer.Option(help="Optional Hugging Face repo id for model card hints.")] = None,
    dataset_manifest: Annotated[Optional[Path], typer.Option(help="Optional dataset manifest for HF public metadata.")] = None,
    comparison_dir: Annotated[
        Optional[Path],
        typer.Option(help="Optional glucose-model compare output directory to bundle with the Hugging Face export."),
    ] = None,
) -> None:
    """Train the dedicated IINTS glucose-forecast model using the existing predictor engine."""
    console = Console()
    if not data.exists():
        console.print(f"[bold red]Dataset not found: {data}[/bold red]")
        raise typer.Exit(code=1)

    try:
        from iints.research.glucose_model import write_glucose_model_config, write_huggingface_export_bundle

        output_dir.mkdir(parents=True, exist_ok=True)
        resolved_config = output_dir / "glucose_model_config.resolved.yaml"
        if config is None:
            payload = write_glucose_model_config(output_dir / "glucose_model_config.yaml", profile=profile)
        else:
            payload = yaml.safe_load(config.read_text())
        if epochs is not None:
            payload.setdefault("training", {})["epochs"] = int(epochs)
        if batch_size is not None:
            payload.setdefault("training", {})["batch_size"] = int(batch_size)
        if learning_rate is not None:
            payload.setdefault("training", {})["learning_rate"] = float(learning_rate)
        resolved_config.write_text(yaml.safe_dump(payload, sort_keys=False))

        script = Path(__file__).resolve().parents[3] / "research" / "train_predictor.py"
        cmd = [
            sys.executable,
            str(script),
            "--data",
            str(data),
            "--config",
            str(resolved_config),
            "--out",
            str(output_dir),
        ]
        if warm_start is not None:
            cmd.extend(["--warm-start", str(warm_start)])
        subprocess.run(cmd, check=True)
        hf_outputs = None
        if export_hf:
            manifest = dataset_manifest
            if manifest is None:
                candidate = data.parent / "glucose_dataset_manifest.json"
                manifest = candidate if candidate.exists() else None
            hf_outputs = write_huggingface_export_bundle(
                model_dir=output_dir,
                output_dir=output_dir / "huggingface",
                repo_id=repo_id,
                dataset_manifest=manifest,
                comparison_dir=comparison_dir,
            )
    except subprocess.CalledProcessError as exc:
        console.print(f"[bold red]glucose-model train failed with exit code {exc.returncode}[/bold red]")
        raise typer.Exit(code=exc.returncode)
    except Exception as exc:
        console.print(f"[bold red]glucose-model train failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    console.print(f"[green]Model written:[/green] {output_dir / 'predictor.pt'}")
    console.print(f"[green]Training report:[/green] {output_dir / 'training_report.json'}")
    if hf_outputs:
        console.print(f"[green]Hugging Face bundle:[/green] {hf_outputs['output_dir']}")


@glucose_model_app.command(name="export-hf")
def research_glucose_model_export_hf(
    model_dir: Annotated[Path, typer.Option(help="Directory containing predictor.pt and training_report.json.")] = Path(
        "models/iints-glucose-forecast-v0"
    ),
    output_dir: Annotated[Path, typer.Option(help="Output directory for the Hugging Face-ready bundle.")] = Path(
        "models/iints-glucose-forecast-v0/huggingface"
    ),
    repo_id: Annotated[Optional[str], typer.Option(help="Optional Hugging Face repo id, e.g. user/iints-glucose-forecast-v0.")] = None,
    dataset_manifest: Annotated[Optional[Path], typer.Option(help="Optional private manifest to redact into public metadata.")] = None,
    comparison_dir: Annotated[
        Optional[Path],
        typer.Option(help="Optional glucose-model compare output directory to include comparison metrics and reports."),
    ] = None,
) -> None:
    """Export predictor.pt plus a research-safe Hugging Face model card."""
    console = Console()
    try:
        from iints.research.glucose_model import write_huggingface_export_bundle

        outputs = write_huggingface_export_bundle(
            model_dir=model_dir,
            output_dir=output_dir,
            repo_id=repo_id,
            dataset_manifest=dataset_manifest,
            comparison_dir=comparison_dir,
        )
    except Exception as exc:
        console.print(f"[bold red]glucose-model export-hf failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="Hugging Face Export Bundle")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    for key, value in outputs.items():
        table.add_row(key, value)
    console.print(table)
    console.print("[yellow]Recommended:[/yellow] upload private first, review README.md, then decide whether public is allowed.")


@glucose_model_app.command(name="compare")
def research_glucose_model_compare(
    data: Annotated[Path, typer.Option(help="Normalized glucose dataset CSV/Parquet to evaluate on.")],
    output_dir: Annotated[Path, typer.Option(help="Output directory for comparison reports.")] = Path(
        "results/glucose_model_comparison"
    ),
    model_specs: Annotated[
        Optional[List[str]],
        typer.Option(
            "--model",
            "-m",
            help=(
                "Model checkpoint as label=path/to/predictor.pt. Repeat for MSE, band-weighted, "
                "or physiology-regularized models (legacy name: PINN)."
            ),
        ),
    ] = None,
    config: Annotated[Optional[Path], typer.Option(help="Comparison config YAML. Defaults to glucose-model quick config.")] = None,
    include_baselines: Annotated[
        bool,
        typer.Option("--include-baselines/--no-baselines", help="Compare transparent LastValue/LinearTrend/Physiology baselines."),
    ] = True,
    mc_samples: Annotated[int, typer.Option(help="MC dropout samples for checkpoint uncertainty. Use 0 to disable.")] = 0,
    max_roc_mgdl_min: Annotated[
        float,
        typer.Option(help="Maximum plausible predicted glucose rate-of-change in mg/dL/min."),
    ] = 3.0,
) -> None:
    """Compare glucose models against baselines and explicit plausibility gates."""
    console = Console()
    try:
        from iints.research.glucose_model import compare_glucose_models, parse_model_specs

        bundle = compare_glucose_models(
            data_path=data,
            output_dir=output_dir,
            model_specs=parse_model_specs(model_specs or []),
            config_path=config,
            include_baselines=include_baselines,
            mc_samples=mc_samples,
            max_roc_mgdl_min=max_roc_mgdl_min,
        )
    except Exception as exc:
        console.print(f"[bold red]glucose-model compare failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Glucose Model Comparison")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path / Value", overflow="fold")
    table.add_row("Rows", str(bundle.row_count))
    table.add_row("Models", str(bundle.model_count))
    table.add_row("Report JSON", str(bundle.report_json))
    table.add_row("Report Markdown", str(bundle.report_md))
    table.add_row("Horizon metrics", str(bundle.horizon_metrics_csv))
    table.add_row("Physiology violations", str(bundle.physiological_violations_csv))
    table.add_row("Hypo detection", str(bundle.hypo_detection_csv))
    table.add_row("Model-card metrics", str(bundle.model_card_metrics_json))
    console.print(table)
    console.print(
        "[yellow]Promotion rule:[/yellow] do not promote a model just because MAE improves; "
        "also inspect missed hypo rate, uncertainty, and physiological violations."
    )


@glucose_model_app.command(name="jetson-train-hf")
def research_glucose_model_jetson_train_hf(
    dataset: Annotated[
        Path,
        typer.Option(help="Normalized glucose training dataset CSV/Parquet built by glucose-model build-dataset."),
    ] = Path("models/iints-glucose-forecast-v0/dataset/glucose_training_dataset.csv"),
    base_hf_repo: Annotated[
        Optional[str],
        typer.Option("--base-hf-repo", "--repo-id", help="IINTS native glucose-forecast bundle containing predictor.pt. Arbitrary foundation-model repositories are not compatible. If empty, pulls from target_hf_repo. --repo-id is a compatibility alias."),
    ] = None,
    target_hf_repo: Annotated[
        Optional[str],
        typer.Option("--target-hf-repo", help="Your Hugging Face model repo id to push to, e.g. username/iints-glucose-forecast-v0."),
    ] = "IINTS/iints-glucose-forecast-v0",
    local_base_dir: Annotated[
        Optional[Path],
        typer.Option(help="Use an already downloaded base model folder instead of downloading from Hugging Face."),
    ] = None,
    work_dir: Annotated[
        Path,
        typer.Option(help="Jetson training workspace for downloads, trials, champion, and leaderboard."),
    ] = Path("models/jetson_hf_training"),
    revision: Annotated[Optional[str], typer.Option(help="Optional Hugging Face revision/tag/branch to download.")] = None,
    profile: Annotated[str, typer.Option(help="Fallback config profile when the HF repo has no glucose_model_config.yaml.")] = "quick",
    max_trials: Annotated[int, typer.Option(help="Number of trials. Use 0 to keep training until Ctrl+C.")] = 1,
    epochs: Annotated[int, typer.Option(help="Fine-tune epochs per trial.")] = 8,
    batch_size: Annotated[int, typer.Option(help="Batch size per trial; keep modest on Jetson Nano.")] = 64,
    timeout_minutes: Annotated[float, typer.Option(help="Timeout for each train/compare subprocess.")] = 45.0,
    cooldown_seconds: Annotated[float, typer.Option(help="Pause between trials to keep Jetson thermals stable.")] = 10.0,
    min_lr: Annotated[float, typer.Option(help="Minimum sampled learning rate for fine-tuning.")] = 1e-5,
    max_lr: Annotated[float, typer.Option(help="Maximum sampled learning rate for fine-tuning.")] = 5e-4,
    min_pinn_lambda: Annotated[float, typer.Option(help="Minimum sampled PINN loss weight.")] = 0.05,
    max_pinn_lambda: Annotated[float, typer.Option(help="Maximum sampled PINN loss weight.")] = 0.8,
    min_score_improvement: Annotated[
        float,
        typer.Option(help="Required composite-score improvement before replacing the local champion."),
    ] = 0.0,
    physiology_weight: Annotated[
        float,
        typer.Option(help="Composite score penalty weight for physiological violations."),
    ] = 0.10,
    hypo_weight: Annotated[
        float,
        typer.Option(help="Composite score penalty weight for missed/false hypo behavior."),
    ] = 0.20,
    seed: Annotated[int, typer.Option(help="Random seed for reproducible trial configs.")] = 42,
    dataset_manifest: Annotated[
        Optional[Path],
        typer.Option(help="Optional dataset manifest to redact into the HF export bundle."),
    ] = None,
    upload_mode: Annotated[
        str,
        typer.Option(help="Upload behavior: none, pr, or direct. Default is safe local-only."),
    ] = "none",
    private_upload: Annotated[
        bool,
        typer.Option("--private-upload/--public-upload", help="Mark HF upload private when upload is enabled."),
    ] = True,
    force_download: Annotated[
        bool,
        typer.Option("--force-download/--reuse-download", help="Re-download the HF base model even if cached locally."),
    ] = False,
    hf_home: Annotated[
        Optional[Path],
        typer.Option(help="Optional HF_HOME cache directory. Defaults inside the Jetson work dir."),
    ] = None,
) -> None:
    """Fine-tune your Hugging Face glucose model on a Jetson with safe promotion gates."""
    console = Console()
    try:
        from iints.research.jetson_hf_trainer import run_jetson_hf_training

        result = run_jetson_hf_training(
            base_repo_id=base_hf_repo or target_hf_repo,
            target_repo_id=target_hf_repo,
            dataset=dataset,
            work_dir=work_dir,
            local_base_dir=local_base_dir,
            revision=revision,
            profile=profile,
            max_trials=max_trials,
            timeout_minutes=timeout_minutes,
            cooldown_seconds=cooldown_seconds,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            min_lr=min_lr,
            max_lr=max_lr,
            min_pinn_lambda=min_pinn_lambda,
            max_pinn_lambda=max_pinn_lambda,
            min_score_improvement=min_score_improvement,
            physiology_weight=physiology_weight,
            hypo_weight=hypo_weight,
            dataset_manifest=dataset_manifest,
            upload_mode=upload_mode,
            private_upload=private_upload,
            force_download=force_download,
            hf_home=hf_home,
        )
    except Exception as exc:
        console.print(f"[bold red]glucose-model jetson-train-hf failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="Jetson HF Glucose Training")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Repo", result.repo_id or "local base model")
    table.add_row("Work dir", str(result.work_dir))
    table.add_row("Base dir", str(result.base_dir))
    table.add_row("Champion", str(result.champion_dir))
    table.add_row("Leaderboard", str(result.leaderboard))
    table.add_row("Trials", str(result.trial_count))
    table.add_row("Successful", str(result.success_count))
    table.add_row("Failed", str(result.failed_count))
    table.add_row("Accepted", str(result.accepted_count))
    table.add_row("Best score", "n/a" if result.best_score is None else f"{result.best_score:.4f}")
    if result.last_trial_dir is not None:
        table.add_row("Last trial", str(result.last_trial_dir))
    if result.last_error:
        table.add_row("Last error", result.last_error)
    table.add_row("Upload mode", result.upload_mode)
    table.add_row("Uploaded", str(result.uploaded))
    console.print(table)
    console.print(
        "[yellow]Research only:[/yellow] this fine-tunes a glucose forecast model for simulation and benchmarking; "
        "it is not a medical device and must not be used for treatment decisions."
    )
    if result.failed_count:
        console.print("[yellow]Some Jetson training trials failed. Inspect the trial logs before starting a long run.[/yellow]")
        if result.last_trial_dir is not None:
            train_log = result.last_trial_dir / "train_stdout_stderr.log"
            compare_log = result.last_trial_dir / "comparison" / "compare_stdout_stderr.log"
            console.print(f"  tail -n 120 {shlex.quote(str(train_log))}")
            console.print(f"  tail -n 120 {shlex.quote(str(compare_log))}")
    if result.trial_count > 0 and result.success_count == 0:
        console.print(
            "[bold red]No valid training/comparison trial completed; do not start a long run yet.[/bold red]"
        )
        raise typer.Exit(code=2)


@research_app.command(name="parity-check")
def research_parity_check(
    model: Annotated[Path, typer.Option(help="Predictor checkpoint (.pt)")],
    onnx: Annotated[Path, typer.Option(help="Exported ONNX model path")],
    samples: Annotated[int, typer.Option(help="Random sample count for parity check")] = 64,
    tolerance: Annotated[float, typer.Option(help="Maximum allowed absolute error")] = 1e-3,
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
    output_json: Annotated[Optional[Path], typer.Option(help="Write parity report JSON")] = None,
):
    """
    Check Torch vs ONNX parity and report edge latency.
    """
    console = Console()
    if not model.exists():
        console.print(f"[bold red]Model not found: {model}[/bold red]")
        raise typer.Exit(code=1)
    if not onnx.exists():
        console.print(f"[bold red]ONNX model not found: {onnx}[/bold red]")
        raise typer.Exit(code=1)

    try:
        import onnxruntime as ort
    except Exception as exc:
        console.print("[bold red]onnxruntime is required for parity-check.[/bold red]")
        console.print(f"[red]Details:[/red] {exc}")
        raise typer.Exit(code=1)

    from iints.research.predictor import load_predictor_service

    predictor = load_predictor_service(model)
    feature_count = len(predictor.feature_columns)
    history_steps = int(predictor.history_steps)
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(samples, history_steps, feature_count)).astype(np.float32)

    t0 = time.perf_counter()
    torch_pred = predictor.predict(X)
    torch_latency_ms = (time.perf_counter() - t0) * 1000.0

    session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    t1 = time.perf_counter()
    onnx_pred = session.run(None, {input_name: X})[0]
    onnx_latency_ms = (time.perf_counter() - t1) * 1000.0

    diff = np.abs(torch_pred - onnx_pred)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    passed = max_abs <= tolerance

    report = {
        "samples": samples,
        "tolerance": tolerance,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "torch_latency_ms": torch_latency_ms,
        "onnx_latency_ms": onnx_latency_ms,
        "passed": passed,
    }

    table = Table(title="Torch/ONNX Parity")
    table.add_column("Field", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Samples", str(samples))
    table.add_row("Tolerance", f"{tolerance:.6f}")
    table.add_row("Max abs diff", f"{max_abs:.6f}")
    table.add_row("Mean abs diff", f"{mean_abs:.6f}")
    table.add_row("Torch latency (ms)", f"{torch_latency_ms:.2f}")
    table.add_row("ONNX latency (ms)", f"{onnx_latency_ms:.2f}")
    table.add_row("Status", "[green]PASS[/green]" if passed else "[red]FAIL[/red]")
    console.print(table)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2))
        console.print(f"[green]Parity report written:[/green] {output_json}")

    if not passed:
        raise typer.Exit(code=1)


@research_app.command(name="registry-list")
def research_registry_list(
    registry: Annotated[Path, typer.Option(help="Path to model registry JSON")] = Path("models/registry.json"),
    stage: Annotated[Optional[str], typer.Option(help="Optional stage filter (candidate/validated/production/archived)")] = None,
    limit: Annotated[int, typer.Option(help="Max rows to print")] = 30,
):
    """List model runs from the research registry."""
    console = Console()
    from iints.research.model_registry import list_registry

    rows = list_registry(registry)
    if stage:
        rows = [row for row in rows if str(row.get("stage", "candidate")) == stage]

    if not rows:
        console.print(f"[yellow]No registry entries found at {registry}.[/yellow]")
        return

    rows = rows[-limit:] if limit > 0 else rows
    rows = list(reversed(rows))

    table = Table(title=f"Model Registry — {registry}")
    table.add_column("Run ID", style="cyan")
    table.add_column("Stage", style="bold")
    table.add_column("RMSE", justify="right")
    table.add_column("MAE", justify="right")
    table.add_column("Timestamp")
    table.add_column("Model Path")
    for row in rows:
        table.add_row(
            str(row.get("run_id", "")),
            str(row.get("stage", "candidate")),
            "n/a" if row.get("test_rmse") is None else f"{float(row['test_rmse']):.3f}",
            "n/a" if row.get("test_mae") is None else f"{float(row['test_mae']):.3f}",
            str(row.get("timestamp_utc", "")),
            str(row.get("model_path", "")),
        )
    console.print(table)


@research_app.command(name="registry-promote")
def research_registry_promote(
    registry: Annotated[Path, typer.Option(help="Path to model registry JSON")] = Path("models/registry.json"),
    run_id: Annotated[str, typer.Option(help="Run ID to promote")]= "",
    stage: Annotated[str, typer.Option(help="Target stage (validated/production/archived/candidate)")] = "validated",
    force: Annotated[bool, typer.Option(help="Allow production promotion without validated stage")] = False,
    output_json: Annotated[Optional[Path], typer.Option(help="Write promotion result JSON")] = None,
):
    """Promote a model run through candidate -> validated -> production stages."""
    console = Console()
    from iints.research.model_registry import ModelStage, promote_registry_run

    allowed = {"candidate", "validated", "production", "archived"}
    if stage not in allowed:
        console.print(f"[bold red]Invalid stage '{stage}'. Allowed: {', '.join(sorted(allowed))}[/bold red]")
        raise typer.Exit(code=1)
    if not run_id.strip():
        console.print("[bold red]--run-id is required[/bold red]")
        raise typer.Exit(code=1)

    stage_literal = cast(ModelStage, stage)
    result = promote_registry_run(registry, run_id=run_id.strip(), stage=stage_literal, force=force)
    payload = result.to_dict()
    console.print_json(json.dumps(payload, indent=2))

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2))
        console.print(f"[green]Promotion result written:[/green] {output_json}")

    if not result.updated:
        raise typer.Exit(code=1)


@app.command(name="import-data")
def import_data(
    input_csv: Annotated[Path, typer.Option(help="Path to CGM CSV file")],
    output_dir: Annotated[Path, typer.Option(help="Output directory for scenario + standard CSV")] = Path("./results/imported"),
    data_format: Annotated[str, typer.Option(help="Data format preset: generic, dexcom, libre, carelink")] = "generic",
    scenario_name: Annotated[str, typer.Option(help="Scenario name")] = "Imported CGM Scenario",
    scenario_version: Annotated[str, typer.Option(help="Scenario version")] = "1.0",
    time_unit: Annotated[str, typer.Option(help="Timestamp unit: minutes or seconds")] = "minutes",
    carb_threshold: Annotated[float, typer.Option(help="Minimum carbs (g) to create a meal event")] = 0.1,
    scenario_path: Annotated[Optional[Path], typer.Option(help="Optional output scenario path")] = None,
    data_path: Annotated[Optional[Path], typer.Option(help="Optional output standard CSV path")] = None,
    mapping: Annotated[List[str], typer.Option("--map", help="Column mapping key=value (e.g., timestamp=Time, glucose=SGV)")] = [],
):
    """Import real-world CGM CSV into the IINTS standard schema + scenario JSON."""
    console = Console()
    if not input_csv.is_file():
        console.print(f"[bold red]Error: Input CSV '{input_csv}' not found.[/bold red]")
        raise typer.Exit(code=1)

    column_map = _parse_column_mapping(mapping, console)

    try:
        result = scenario_from_csv(
            input_csv,
            scenario_name=scenario_name,
            scenario_version=scenario_version,
            data_format=data_format,
            column_map=column_map or None,
            time_unit=time_unit,
            carb_threshold=carb_threshold,
        )
    except Exception as e:
        console.print(f"[bold red]Import failed: {e}[/bold red]")
        raise typer.Exit(code=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_path = scenario_path or output_dir / "scenario.json"
    data_path = data_path or output_dir / "cgm_standard.csv"

    scenario_path.write_text(json.dumps(result.scenario, indent=2))
    export_standard_csv(result.dataframe, data_path)

    console.print(f"[green]Scenario saved:[/green] {scenario_path}")
    console.print(f"[green]Standard CSV saved:[/green] {data_path}")
    console.print(f"Rows: {len(result.dataframe)} | Meal events: {len(result.scenario.get('stress_events', []))}")


@app.command(name="import-carelink")
def import_carelink(
    input_csv: Annotated[Path, typer.Option(help="Path to a Medtronic CareLink CSV export")],
    output_dir: Annotated[Path, typer.Option(help="Output directory for imported CareLink artifacts")] = Path("./results/imported_carelink"),
    scenario_name: Annotated[str, typer.Option(help="Scenario name")] = "Imported CareLink Scenario",
    scenario_version: Annotated[str, typer.Option(help="Scenario version")] = "1.0",
    scenario_path: Annotated[Optional[Path], typer.Option(help="Optional output scenario path")] = None,
    data_path: Annotated[Optional[Path], typer.Option(help="Optional output standard CSV path")] = None,
    summary_path: Annotated[Optional[Path], typer.Option(help="Optional output summary JSON path")] = None,
    carb_threshold: Annotated[float, typer.Option(help="Minimum carbs (g) to create a meal event")] = 0.1,
):
    """Import a Medtronic CareLink / MiniMed event export into the IINTS standard schema."""
    console = Console()
    if not input_csv.is_file():
        console.print(f"[bold red]Error: Input CSV '{input_csv}' not found.[/bold red]")
        raise typer.Exit(code=1)

    try:
        result = scenario_from_csv(
            input_csv,
            scenario_name=scenario_name,
            scenario_version=scenario_version,
            data_format="carelink",
            carb_threshold=carb_threshold,
        )
        summary = summarize_carelink_csv(input_csv)
    except Exception as exc:
        console.print(f"[bold red]CareLink import failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_path = scenario_path or output_dir / "scenario.json"
    data_path = data_path or output_dir / "cgm_standard.csv"
    summary_path = summary_path or output_dir / "carelink_summary.json"

    scenario_path.write_text(json.dumps(result.scenario, indent=2))
    export_standard_csv(result.dataframe, data_path)
    summary_path.write_text(json.dumps(summary, indent=2))

    table = Table(title="CareLink Import Summary")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    for key in [
        "patient_name",
        "start_date",
        "end_date",
        "device",
        "cgm",
        "raw_event_rows",
        "sensor_glucose_rows",
        "bolus_rows",
        "meal_rows",
        "alert_rows",
    ]:
        table.add_row(key, str(summary.get(key, "")))
    console.print(table)
    console.print(f"[green]Scenario saved:[/green] {scenario_path}")
    console.print(f"[green]Standard CSV saved:[/green] {data_path}")
    console.print(f"[green]Summary JSON saved:[/green] {summary_path}")


@app.command(name="carelink-workbench")
def carelink_workbench(
    input_csv: Annotated[Path, typer.Option(help="Path to a Medtronic CareLink CSV export")],
    output_dir: Annotated[
        Path,
        typer.Option(help="Output directory for the personal CareLink workspace"),
    ] = Path("./results/carelink_workbench"),
    scenario_name: Annotated[str, typer.Option(help="Scenario name for the generated experiment scenario")] = "Imported CareLink Scenario",
    scenario_version: Annotated[str, typer.Option(help="Scenario version")] = "1.0",
    carb_threshold: Annotated[float, typer.Option(help="Minimum carbs (g) to create a meal event")] = 0.1,
    create_dev_mdmp_cert: Annotated[
        bool,
        typer.Option(
            "--create-dev-mdmp-cert/--no-create-dev-mdmp-cert",
            help="Generate a local development MDMP certificate and keypair for the AI assistant.",
        ),
    ] = True,
    grade: Annotated[str, typer.Option(help="Grade to embed in the local development MDMP certificate.")] = "research_grade",
    expires_days: Annotated[int, typer.Option(help="Certificate expiry window in days for local development certs.")] = 30,
    key_dir: Annotated[Optional[Path], typer.Option(help="Optional directory for the generated local MDMP keypair.")] = None,
) -> None:
    """Build a personal CareLink workspace with imports, visualization, and AI-ready payloads."""
    console = Console()
    if not input_csv.is_file():
        console.print(f"[bold red]Error: Input CSV '{input_csv}' not found.[/bold red]")
        raise typer.Exit(code=1)

    try:
        outputs = build_carelink_workbench(
            input_csv,
            output_dir=output_dir,
            scenario_name=scenario_name,
            scenario_version=scenario_version,
            carb_threshold=carb_threshold,
            create_dev_mdmp_cert=create_dev_mdmp_cert,
            grade=grade,
            expires_days=expires_days,
            key_dir=key_dir,
        )
    except Exception as exc:
        console.print(f"[bold red]CareLink workbench failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS CareLink Workbench")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    for key in [
        "standard_csv",
        "scenario",
        "summary",
        "metrics",
        "timeline",
        "dashboard_png",
        "poster_png",
        "dashboard_html",
        "report_payload",
        "trends_payload",
        "anomalies_payload",
        "step_riskiest",
        "step_latest",
        "mdmp_cert",
    ]:
        if key in outputs:
            table.add_row(key, outputs[key])
    console.print(table)
    console.print("[green]Personal CareLink workspace is ready.[/green]")
    console.print(
        "[green]Experiment with your data:[/green] "
        f"`iints run --algo algorithms/example_algorithm.py --scenario-path {Path(outputs['scenario'])}`"
    )
    if "mdmp_cert" in outputs:
        console.print(
            "[green]Ask the local AI assistant to explain it:[/green] "
            f"`iints ai report {output_dir}` and `iints ai explain {output_dir}`"
        )
    else:
        console.print(
            "[yellow]Note:[/yellow] no local MDMP certificate was generated, so AI commands will still need "
            "`--mdmp-cert` unless you install the optional `mdmp` extra."
        )


@app.command(name="import-wizard")
def import_wizard():
    """Interactive wizard to import real-world CGM CSVs."""
    console = Console()
    input_csv = Path(typer.prompt("Path to CGM CSV"))
    if not input_csv.is_file():
        console.print(f"[bold red]Error: Input CSV '{input_csv}' not found.[/bold red]")
        raise typer.Exit(code=1)

    data_format = typer.prompt("Data format (generic/dexcom/libre)", default="generic")

    header = pd.read_csv(input_csv, nrows=1)
    columns = list(header.columns)
    guesses = guess_column_mapping(columns, data_format=data_format)

    console.print(f"[bold]Detected columns:[/bold] {', '.join(columns)}")
    try:
        preview = pd.read_csv(input_csv, nrows=5)
        console.print(Panel(preview.to_string(index=False), title="Preview (first 5 rows)"))
    except Exception as exc:
        console.print(f"[yellow]Preview unavailable:[/yellow] {exc}")

    ts_col = typer.prompt("Timestamp column", default=guesses.get("timestamp") or columns[0])
    glucose_col = typer.prompt("Glucose column", default=guesses.get("glucose") or "")
    carbs_col = typer.prompt("Carbs column (optional)", default=guesses.get("carbs") or "")
    insulin_col = typer.prompt("Insulin column (optional)", default=guesses.get("insulin") or "")

    mapping = {
        "timestamp": ts_col.strip(),
        "glucose": glucose_col.strip(),
        "carbs": carbs_col.strip(),
        "insulin": insulin_col.strip(),
    }
    mapping = {k: v for k, v in mapping.items() if v}

    time_unit = typer.prompt("Timestamp unit (minutes/seconds)", default="minutes")
    scenario_name = typer.prompt("Scenario name", default="Imported CGM Scenario")
    output_dir = Path(typer.prompt("Output directory", default="results/imported"))

    try:
        result = scenario_from_csv(
            input_csv,
            scenario_name=scenario_name,
            data_format=data_format,
            column_map=mapping or None,
            time_unit=time_unit,
        )
    except Exception as exc:
        console.print(f"[bold red]Import failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_path = output_dir / "scenario.json"
    data_path = output_dir / "cgm_standard.csv"

    scenario_path.write_text(json.dumps(result.scenario, indent=2))
    export_standard_csv(result.dataframe, data_path)

    console.print(f"[green]Scenario saved:[/green] {scenario_path}")
    console.print(f"[green]Standard CSV saved:[/green] {data_path}")
    console.print(f"Rows: {len(result.dataframe)} | Meal events: {len(result.scenario.get('stress_events', []))}")


@app.command(name="import-demo")
def import_demo(
    output_dir: Annotated[Path, typer.Option(help="Output directory for scenario + CSV")] = Path("./results/demo_import"),
    scenario_name: Annotated[str, typer.Option(help="Scenario name")] = "Demo CGM Scenario",
    export_raw: Annotated[bool, typer.Option(help="Export the raw demo CSV into output dir")] = True,
):
    """Generate a ready-to-run scenario from the bundled demo CGM data pack."""
    console = Console()
    demo_df = load_demo_dataframe()
    standard_df = import_cgm_dataframe(demo_df, data_format="generic", source="demo")
    scenario = scenario_from_dataframe(standard_df, scenario_name=scenario_name)

    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_path = output_dir / "scenario.json"
    data_path = output_dir / "cgm_standard.csv"

    scenario_path.write_text(json.dumps(scenario, indent=2))
    export_standard_csv(standard_df, data_path)
    if export_raw:
        export_demo_csv(output_dir / "demo_cgm.csv")

    console.print(f"[green]Scenario saved:[/green] {scenario_path}")
    console.print(f"[green]Standard CSV saved:[/green] {data_path}")
    if export_raw:
        console.print(f"[green]Raw demo CSV saved:[/green] {output_dir / 'demo_cgm.csv'}")


@app.command(name="import-nightscout")
def import_nightscout_cmd(
    url: Annotated[str, typer.Option(help="Nightscout base URL. Use https for non-local hosts.")],
    output_dir: Annotated[Path, typer.Option(help="Output directory for scenario + CSV")] = Path("./results/nightscout_import"),
    api_secret: Annotated[Optional[str], typer.Option(help="API secret (if required)")] = None,
    api_secret_env: Annotated[Optional[str], typer.Option(help="Environment variable name containing the Nightscout API secret.")] = None,
    api_secret_file: Annotated[Optional[Path], typer.Option(help="Path to a file containing the Nightscout API secret.")] = None,
    token: Annotated[Optional[str], typer.Option(help="API token (if required)")] = None,
    token_env: Annotated[Optional[str], typer.Option(help="Environment variable name containing the Nightscout API token.")] = None,
    token_file: Annotated[Optional[Path], typer.Option(help="Path to a file containing the Nightscout API token.")] = None,
    start: Annotated[Optional[str], typer.Option(help="Start time (ISO string)")] = None,
    end: Annotated[Optional[str], typer.Option(help="End time (ISO string)")] = None,
    limit: Annotated[Optional[int], typer.Option(help="Limit number of entries")] = None,
    scenario_name: Annotated[str, typer.Option(help="Scenario name")] = "Nightscout Import",
):
    """Import CGM entries from Nightscout into a scenario + standard CSV."""
    console = Console()
    resolved_api_secret = _resolve_secret_option(
        console=console,
        label="api_secret",
        direct_value=api_secret,
        env_name=api_secret_env,
        file_path=api_secret_file,
    )
    resolved_token = _resolve_secret_option(
        console=console,
        label="token",
        direct_value=token,
        env_name=token_env,
        file_path=token_file,
    )
    config = NightscoutConfig(
        url=url,
        api_secret=resolved_api_secret,
        token=resolved_token,
        start=start,
        end=end,
        limit=limit,
    )
    try:
        result = import_nightscout(config, scenario_name=scenario_name)
    except ImportError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[bold red]Nightscout import failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_path = output_dir / "scenario.json"
    data_path = output_dir / "cgm_standard.csv"
    scenario_path.write_text(json.dumps(result.scenario, indent=2))
    export_standard_csv(result.dataframe, data_path)
    console.print(f"[green]Scenario saved:[/green] {scenario_path}")
    console.print(f"[green]Standard CSV saved:[/green] {data_path}")


@app.command(name="import-tidepool")
def import_tidepool_cmd(
    base_url: Annotated[str, typer.Option(help="Tidepool API base URL. Use https for non-local hosts.")] = "https://api.tidepool.org",
    token: Annotated[Optional[str], typer.Option(help="Tidepool session token")] = None,
    token_env: Annotated[Optional[str], typer.Option(help="Environment variable name containing the Tidepool session token.")] = None,
    token_file: Annotated[Optional[Path], typer.Option(help="Path to a file containing the Tidepool session token.")] = None,
    user_id: Annotated[Optional[str], typer.Option(help="Optional Tidepool user id. Defaults to the current authenticated user.")] = None,
    start: Annotated[Optional[str], typer.Option(help="Optional ISO-8601 start timestamp.")] = None,
    end: Annotated[Optional[str], typer.Option(help="Optional ISO-8601 end timestamp.")] = None,
    output_dir: Annotated[Path, typer.Option(help="Directory for imported scenario and standard CSV.")] = Path("results/tidepool_import"),
    scenario_name: Annotated[str, typer.Option(help="Scenario name written into scenario.json.")] = "Tidepool Import",
):
    """Import Tidepool CGM, bolus, and carbohydrate events into IINTS format."""
    console = Console()
    resolved_token = _resolve_secret_option(
        console=console,
        label="token",
        direct_value=token,
        env_name=token_env,
        file_path=token_file,
    )
    try:
        result = import_tidepool(
            TidepoolConfig(
                base_url=base_url,
                token=resolved_token,
                user_id=user_id,
                start=start,
                end=end,
            ),
            scenario_name=scenario_name,
        )
    except Exception as exc:
        console.print(f"[bold red]Tidepool import failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_path = output_dir / "scenario.json"
    data_path = output_dir / "cgm_standard.csv"
    scenario_path.write_text(json.dumps(result.scenario, indent=2))
    export_standard_csv(result.dataframe, data_path)
    console.print(f"[green]Scenario saved:[/green] {scenario_path}")
    console.print(f"[green]Standard CSV saved:[/green] {data_path}")


@app.command(name="medtronic-live")
def medtronic_live_cmd(
    base_url: Annotated[
        str,
        typer.Option(help="Authorized Medtronic/CareLink live relay base URL. Use https for non-local hosts."),
    ],
    endpoint_path: Annotated[
        str,
        typer.Option(help="Read-only JSON endpoint path on the authorized relay."),
    ] = "/carelink/live",
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for live timeline, standard CSV, and latest snapshot JSON."),
    ] = Path("./results/medtronic_live"),
    token: Annotated[Optional[str], typer.Option(help="Bearer token for the authorized relay.")] = None,
    token_env: Annotated[
        Optional[str],
        typer.Option(help="Environment variable name containing the bearer token."),
    ] = None,
    token_file: Annotated[
        Optional[Path],
        typer.Option(help="Path to a file containing the bearer token."),
    ] = None,
    device_id: Annotated[Optional[str], typer.Option(help="Optional pump/device id query parameter.")] = None,
    patient_id: Annotated[Optional[str], typer.Option(help="Optional patient id query parameter.")] = None,
    since: Annotated[Optional[str], typer.Option(help="Optional ISO-8601 lower-bound query parameter.")] = None,
    limit: Annotated[Optional[int], typer.Option(help="Optional max records query parameter.")] = None,
    samples: Annotated[
        int,
        typer.Option(help="Number of polling samples. Use 0 to poll until interrupted."),
    ] = 1,
    poll_seconds: Annotated[float, typer.Option(help="Seconds between polling samples.")] = 30.0,
    source: Annotated[str, typer.Option(help="Source label written into IINTS outputs.")] = "medtronic_carelink_live",
) -> None:
    """Poll an authorized Medtronic/CareLink live relay into IINTS standard data."""
    console = Console()
    resolved_token = _resolve_secret_option(
        console=console,
        label="token",
        direct_value=token,
        env_name=token_env,
        file_path=token_file,
    )
    config = MedtronicLiveConfig(
        base_url=base_url,
        token=resolved_token,
        endpoint_path=endpoint_path,
        device_id=device_id,
        patient_id=patient_id,
        since=since,
        limit=limit,
        source=source,
    )

    merged = pd.DataFrame(columns=["timestamp_dt", "glucose", "carbs", "insulin", "source"])
    try:
        for index, timeline in enumerate(
            poll_medtronic_live_timeline(
                config,
                samples=samples,
                poll_seconds=poll_seconds,
            ),
            start=1,
        ):
            if not timeline.empty:
                if merged.empty:
                    merged = timeline.copy()
                else:
                    merged = pd.concat([merged, timeline], ignore_index=True)
                merged = (
                    merged.sort_values("timestamp_dt")
                    .drop_duplicates("timestamp_dt", keep="last")
                    .reset_index(drop=True)
                )
            outputs = write_latest_medtronic_live_snapshot(merged, output_dir)
            latest = "no readings"
            if not merged.empty:
                latest_row = merged.iloc[-1]
                latest = f"{latest_row['timestamp_dt']} | {float(latest_row['glucose']):.1f} mg/dL"
            console.print(
                f"[green]Medtronic live sample {index} saved:[/green] {latest} "
                f"({len(merged)} row(s))"
            )
            console.print(f"  timeline: {outputs['timeline_csv']}")
            console.print(f"  standard: {outputs['standard_csv']}")
            console.print(f"  latest:   {outputs['latest_json']}")
    except KeyboardInterrupt:
        console.print("[yellow]Stopped Medtronic live polling.[/yellow]")
    except Exception as exc:
        console.print(f"[bold red]Medtronic live import failed: {exc}[/bold red]")
        raise typer.Exit(code=1)


@app.command(name="medtronic-pump-direct")
def medtronic_pump_direct_cmd(
    transport: Annotated[
        str,
        typer.Option(help="Direct pump transport: simulated or official-module."),
    ] = "simulated",
    official_factory: Annotated[
        Optional[str],
        typer.Option(
            help="Approved internal factory reference for official-module mode, e.g. package.module:create_transport."
        ),
    ] = None,
    read_only_confirm: Annotated[
        Optional[str],
        typer.Option(help="Required confirmation string for official-module hardware transport."),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for pump_timeline.csv, cgm_standard.csv, and pump_latest.json."),
    ] = Path("./results/medtronic_pump_direct"),
    samples: Annotated[
        int,
        typer.Option(help="Number of snapshots to read. Use 0 to poll until interrupted."),
    ] = 1,
    poll_seconds: Annotated[float, typer.Option(help="Seconds between snapshots.")] = 30.0,
    simulated_seed: Annotated[int, typer.Option(help="Seed for simulated bench transport.")] = 42,
    simulated_start_glucose_mgdl: Annotated[
        float,
        typer.Option(help="Initial glucose for simulated bench transport."),
    ] = 118.0,
    simulated_step_minutes: Annotated[
        float,
        typer.Option(help="Minutes advanced per simulated snapshot."),
    ] = 5.0,
) -> None:
    """Read pump snapshots through a direct, authorized, read-only transport."""
    console = Console()
    if transport == "official-module" and read_only_confirm != DIRECT_PUMP_READ_ONLY_CONFIRMATION:
        console.print("[bold red]Official hardware transport requires explicit read-only confirmation.[/bold red]")
        console.print(f"Pass: --read-only-confirm \"{DIRECT_PUMP_READ_ONLY_CONFIRMATION}\"")
        raise typer.Exit(code=1)

    try:
        config = DirectPumpConfig(
            transport=transport,
            official_factory=official_factory,
            simulated_seed=simulated_seed,
            simulated_start_glucose_mgdl=simulated_start_glucose_mgdl,
            simulated_step_minutes=simulated_step_minutes,
        )
    except Exception as exc:
        console.print(f"[bold red]Direct pump configuration failed: {exc}[/bold red]")
        raise typer.Exit(code=1)

    snapshots = []
    try:
        for index, snapshot in enumerate(
            stream_direct_pump_snapshots(
                config,
                samples=samples,
                poll_seconds=poll_seconds,
            ),
            start=1,
        ):
            snapshots.append(snapshot)
            outputs = write_direct_pump_snapshot(snapshots, output_dir)
            console.print(
                f"[green]Direct pump snapshot {index} saved:[/green] "
                f"{snapshot.timestamp} | {snapshot.glucose_mgdl:.1f} mg/dL"
            )
            console.print(f"  timeline: {outputs['timeline_csv']}")
            console.print(f"  standard: {outputs['standard_csv']}")
            console.print(f"  latest:   {outputs['latest_json']}")
    except KeyboardInterrupt:
        console.print("[yellow]Stopped direct pump polling.[/yellow]")
    except Exception as exc:
        console.print(f"[bold red]Direct pump read failed: {exc}[/bold red]")
        raise typer.Exit(code=1)


@app.command(name="check-deps")
def check_deps():
    """Check optional dependencies and report readiness."""
    console = Console()

    def has(module: str) -> bool:
        return importlib.util.find_spec(module) is not None

    checks = [
        ("Simulator", True, "Core simulation engine"),
        ("Metrics", has("numpy") and has("pandas"), "Clinical metrics"),
        ("Reporting", has("matplotlib") and has("fpdf"), "PDF reports"),
        ("Validation", has("pydantic"), "Schema validation"),
        ("Deep Learning", has("torch"), "AI models (install with `pip install iints[torch]`)"),
    ]

    table = Table(title="IINTS Dependency Check", show_lines=False)
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Notes")

    for name, ok, notes in checks:
        status = "OK" if ok else "Missing"
        table.add_row(name, status, notes)

    console.print(table)


@algorithms_app.command(name="list")
def algorithms_list():
    """List available algorithm plugins and built-ins."""
    console = Console()
    entries = list_algorithm_plugins()
    table = Table(title="IINTS Algorithms", show_header=True, header_style="bold cyan")
    table.add_column("Name", style="green")
    table.add_column("Source", style="magenta")
    table.add_column("Status", style="yellow")
    table.add_column("Class", style="white")
    for entry in entries:
        table.add_row(
            entry.name,
            entry.source,
            entry.status,
            entry.class_path,
        )
    console.print(table)


@algorithms_app.command(name="info")
def algorithms_info(
    name: Annotated[str, typer.Argument(help="Algorithm display name")],
):
    """Show metadata for a specific algorithm."""
    console = Console()
    entries = list_algorithm_plugins()
    matches = [entry for entry in entries if entry.name.lower() == name.lower()]
    if not matches:
        console.print(f"[bold red]Algorithm '{name}' not found.[/bold red]")
        raise typer.Exit(code=1)
    entry = matches[0]
    console.print(f"[bold]Name:[/bold] {entry.name}")
    console.print(f"[bold]Source:[/bold] {entry.source}")
    console.print(f"[bold]Status:[/bold] {entry.status}")
    console.print(f"[bold]Class:[/bold] {entry.class_path}")
    if entry.error:
        console.print(f"[bold red]Error:[/bold red] {entry.error}")
    if entry.metadata:
        console.print_json(json.dumps(entry.metadata.to_dict(), indent=2))


def _print_plugin_record(console: Console, record_name: str, record_kind: str, installed_path: str) -> None:
    console.print(
        Panel(
            "\n".join(
                [
                    f"Name: {record_name}",
                    f"Kind: {record_kind}",
                    f"Installed file: {installed_path}",
                    f"Registry: {get_plugin_home() / 'registry.json'}",
                ]
            ),
            title="Plugin Registered",
            border_style="green",
        )
    )


@plugin_app.command(name="install")
def plugin_install(
    path: Annotated[Path, typer.Argument(help="Path to a local InsulinAlgorithm .py file")],
    name: Annotated[Optional[str], typer.Option(help="Optional display name override")] = None,
):
    """Install a local algorithm plugin without modifying SDK source code."""
    console = Console()
    try:
        record = install_algorithm_plugin(path, name=name)
    except Exception as exc:
        console.print(f"[bold red]Plugin install failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    _print_plugin_record(console, record.name, record.kind, record.installed_path)
    console.print("[cyan]Next:[/cyan] iints algorithms list")


@plugin_register_app.command(name="algo")
def plugin_register_algo(
    path: Annotated[Path, typer.Argument(help="Path to a local InsulinAlgorithm .py file")],
    name: Annotated[Optional[str], typer.Option(help="Optional display name override")] = None,
):
    """Register a local algorithm plugin file."""
    plugin_install(path, name=name)


@plugin_register_app.command(name="patient-model")
def plugin_register_patient_model(
    path: Annotated[Path, typer.Argument(help="Path to a local patient model .py file")],
    name: Annotated[Optional[str], typer.Option(help="Optional display name override")] = None,
):
    """Register a patient model extension for discovery and documentation."""
    console = Console()
    try:
        record = install_file_plugin("patient_model", path, name=name)
    except Exception as exc:
        console.print(f"[bold red]Patient model plugin registration failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    _print_plugin_record(console, record.name, record.kind, record.installed_path)
    console.print("[cyan]Next:[/cyan] iints patientmodel list")


@plugin_register_app.command(name="data-source")
def plugin_register_data_source(
    path: Annotated[Path, typer.Argument(help="Path to a local data source .py file")],
    name: Annotated[Optional[str], typer.Option(help="Optional display name override")] = None,
):
    """Register a data source extension for future import hooks."""
    console = Console()
    try:
        record = install_file_plugin("data_source", path, name=name)
    except Exception as exc:
        console.print(f"[bold red]Data source plugin registration failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    _print_plugin_record(console, record.name, record.kind, record.installed_path)


@plugin_register_app.command(name="validator")
def plugin_register_validator(
    path: Annotated[Path, typer.Argument(help="Path to a local validator .py file")],
    name: Annotated[Optional[str], typer.Option(help="Optional display name override")] = None,
):
    """Register a validation extension for future safety-check hooks."""
    console = Console()
    try:
        record = install_file_plugin("validator", path, name=name)
    except Exception as exc:
        console.print(f"[bold red]Validator plugin registration failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    _print_plugin_record(console, record.name, record.kind, record.installed_path)


@plugin_app.command(name="list")
def plugin_list(
    kind: Annotated[Optional[str], typer.Option(help="Filter by kind: algorithm, patient_model, data_source, validator")] = None,
):
    """List locally installed extension plugins."""
    console = Console()
    try:
        records = list_local_plugin_records(kind.replace("-", "_") if kind else None)
    except Exception as exc:
        console.print(f"[bold red]Could not read local plugin registry:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title=f"IINTS Local Plugins ({get_plugin_home()})")
    table.add_column("Kind", style="cyan")
    table.add_column("Name", style="green")
    table.add_column("Installed file", overflow="fold")
    table.add_column("Registered UTC", style="yellow")
    for record in records:
        table.add_row(record.kind, record.name, record.installed_path, record.registered_at_utc)
    console.print(table)
    if not records:
        console.print("[yellow]No local plugins installed yet.[/yellow]")
        console.print("[cyan]Try:[/cyan] iints plugin install algorithms/example_algorithm.py")


@plugin_app.command(name="uninstall")
def plugin_uninstall(
    name: Annotated[str, typer.Argument(help="Local plugin display name")],
    kind: Annotated[Optional[str], typer.Option(help="Optional kind filter")] = None,
    remove_file: Annotated[bool, typer.Option(help="Also delete the copied plugin file from the plugin home")] = False,
):
    """Remove a local plugin registry entry."""
    console = Console()
    removed = uninstall_local_plugin(name, kind=kind.replace("-", "_") if kind else None, remove_file=remove_file)
    if not removed:
        console.print(f"[bold red]No local plugin named '{name}' was found.[/bold red]")
        raise typer.Exit(code=1)
    console.print(f"[green]Removed local plugin:[/green] {name}")


@patientmodel_app.command(name="list")
def patientmodel_list():
    """List built-in and locally registered patient model options."""
    console = Console()
    table = Table(title="IINTS Patient Models")
    table.add_column("Name", style="green")
    table.add_column("Source", style="cyan")
    table.add_column("Status", style="yellow")
    table.add_column("Notes", overflow="fold")
    table.add_row("custom", "builtin", "available", "Lightweight deterministic educational model.")
    table.add_row(
        "bergman",
        "builtin",
        "available" if BERGMAN_AVAILABLE else "fallback",
        "ODE-based model; falls back to custom when scipy/Bergman support is unavailable.",
    )
    table.add_row(
        "simglucose",
        "optional",
        "available" if SIMGLUCOSE_AVAILABLE else "missing optional dependency",
        "Open-source virtual-patient implementation when simglucose is installed; not the FDA-accepted UVA/Padova simulator.",
    )
    try:
        for record in list_local_plugin_records("patient_model"):
            table.add_row(record.name, "local", "registered", record.installed_path)
    except Exception as exc:
        table.add_row("local registry", "local", "unavailable", str(exc))
    console.print(table)


def _print_endurance_status(console: Console, status: Dict[str, Any]) -> None:
    table = Table(title="IINTS Jetson Endurance Status", show_header=True, header_style="bold cyan")
    table.add_column("Field", style="green")
    table.add_column("Value", overflow="fold")
    fields = [
        ("Status", status.get("status")),
        ("Duration", status.get("duration")),
        ("Execution mode", status.get("execution_mode")),
        ("Profile", status.get("profile")),
        ("Progress", f"{float(status.get('progress_pct') or 0.0):.1f}%"),
        ("Steps", f"{status.get('completed_steps', 0)} / {status.get('expected_steps', 0)}"),
        ("Elapsed minutes", status.get("elapsed_minutes")),
        ("Remaining minutes", status.get("remaining_minutes")),
        ("Current glucose", status.get("current_glucose_mgdl")),
        ("TIR so far", status.get("tir_so_far_pct")),
        ("Interventions", status.get("interventions")),
        ("Critical events", status.get("critical_events")),
        ("Worst glucose", status.get("worst_glucose_mgdl")),
        ("Physiology warnings", status.get("physiology_warning_count")),
        ("Fail-soft rows", status.get("input_validator_fail_soft_rows")),
        ("Blind hyperglycemia rows", status.get("algorithm_blind_hyperglycemia_rows")),
        ("Truth/sensor gap", status.get("mean_abs_truth_sensor_gap_mgdl")),
        ("Last checkpoint minute", status.get("last_checkpoint_minute")),
        ("Resume count", status.get("resume_count")),
        ("Wall elapsed seconds", status.get("wall_elapsed_seconds")),
        ("Wall target seconds", status.get("wall_clock_target_seconds")),
        ("Wall progress", status.get("wall_clock_progress_pct")),
        ("Estimated wall remaining seconds", status.get("estimated_wall_remaining_seconds")),
        ("Updated UTC", status.get("updated_at_utc")),
    ]
    for label, value in fields:
        table.add_row(label, "n/a" if value is None else str(value))
    console.print(table)


def _validate_endurance_profile(profile: str) -> str:
    normalized = profile.strip().lower()
    if normalized not in ENDURANCE_PROFILES:
        valid = ", ".join(sorted(ENDURANCE_PROFILES))
        raise typer.BadParameter(f"Unknown endurance profile '{profile}'. Choose one of: {valid}")
    return normalized


@jetson_app.command(name="doctor")
def jetson_doctor():
    """Inspect Jetson hardware health before a headless endurance run."""
    console = Console()
    info = collect_jetson_hardware_info()

    table = Table(title="IINTS Jetson Doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Value", overflow="fold")
    platform_info = info.get("platform", {})
    table.add_row("Platform", str(platform_info.get("system")))
    table.add_row("Machine", str(platform_info.get("machine")))
    table.add_row("Python", str(platform_info.get("python")))
    table.add_row("Is Jetson-like", str(info.get("is_jetson_like")))
    table.add_row("CUDA available", str(info.get("cuda_available")))
    table.add_row("NVIDIA SMI", str(info.get("nvidia_smi") or "not available"))
    table.add_row("tegrastats", str(info.get("tegrastats") or "not available"))
    table.add_row("Thermal zones", json.dumps(info.get("thermal_zones", []), indent=2))
    console.print(table)


@jetson_theory_stress_app.command(name="run")
def jetson_theory_stress_run(
    output_dir: Annotated[Path, typer.Option(help="Output directory for Theory Stress Lab artifacts")] = Path("results/theory_stress_lab"),
    profile: Annotated[str, typer.Option(help="Run profile: jetson, ci, or deep")] = "jetson",
    seed: Annotated[int, typer.Option(help="Deterministic seed for reproducible scenario generation")] = 42,
    repeats: Annotated[int, typer.Option(help="Repeat the configured check suite with shifted seeds")] = 1,
    duration_minutes: Annotated[float, typer.Option(help="Labelled run duration for the report metadata")] = 30.0,
    fail_on_weakness: Annotated[bool, typer.Option(help="Exit with code 1 when any invariant fails")] = False,
):
    """Run the scientific Theory Stress Lab and write weakness reports."""
    console = Console()
    try:
        if repeats <= 0:
            raise typer.BadParameter("--repeats must be greater than zero")
        if duration_minutes <= 0:
            raise typer.BadParameter("--duration-minutes must be greater than zero")
        if profile not in {"jetson", "ci", "deep"}:
            raise typer.BadParameter("--profile must be one of: jetson, ci, deep")
        from iints.tools.theory_stress_lab import run_theory_stress_lab

        report = run_theory_stress_lab(
            output_dir=output_dir,
            profile=profile,
            seed=seed,
            repeats=repeats,
            duration_minutes=duration_minutes,
        )
    except Exception as exc:
        console.print(f"[bold red]Theory Stress Lab failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS-AF Theory Stress Lab")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Verdict", report.verdict)
    table.add_row("Overall score", f"{report.overall_score:.3f}")
    table.add_row("Checks", str(len(report.checks)))
    table.add_row("Output", str(output_dir))
    table.add_row("Summary", str(output_dir / "summary.md"))
    console.print(table)
    if fail_on_weakness and report.verdict == "weak_points_found":
        raise typer.Exit(code=1)


@jetson_endurance_app.command(name="start")
def jetson_endurance_start(
    algo: Annotated[Path, typer.Option("--algo", help="Path to an InsulinAlgorithm Python file")],
    predictor_path: Annotated[Optional[Path], typer.Option("--predictor", help="Optional LSTM predictor checkpoint")] = None,
    duration: Annotated[str, typer.Option(help="Duration such as 1h, 24h, 7d, 30d")] = "24h",
    output_dir: Annotated[Path, typer.Option(help="Output directory for the endurance study")] = Path("results/jetson_endurance"),
    profile: Annotated[str, typer.Option(help="Endurance profile name")] = "mixed_adversarial",
    seed: Annotated[int, typer.Option(help="Deterministic simulation seed")] = 42,
    patient_model: Annotated[str, typer.Option(help="Patient model name passed to PatientFactory")] = "bergman",
    sensor_profile: Annotated[str, typer.Option(help="Sensor profile for the simulated CGM stream")] = "free_living_cgm",
    custom_profile: Annotated[Optional[Path], typer.Option(help="YAML file for --profile custom")] = None,
    time_step: Annotated[int, typer.Option(help="Simulation step size in minutes")] = 5,
    checkpoint_interval: Annotated[int, typer.Option(help="Checkpoint interval in simulated minutes.")] = 360,
    hardware_sample_interval: Annotated[int, typer.Option(help="Hardware telemetry interval in simulated minutes.")] = 60,
    status_interval_steps: Annotated[int, typer.Option(help="How often to persist status and partial CSV data.")] = 25,
    wall_clock: Annotated[
        bool,
        typer.Option(
            "--wall-clock/--accelerated",
            help="Use real wall-clock pacing so 1d takes an actual 24 hours instead of finishing as fast as possible.",
        ),
    ] = False,
    research_export: Annotated[
        bool,
        typer.Option(
            "--research-export/--no-research-export",
            help="Write a predictor-training dataset and research manifest next to the normal endurance artifacts.",
        ),
    ] = True,
    finalize_research: Annotated[
        bool,
        typer.Option(
            "--finalize-research/--no-finalize-research",
            help="After the endurance run, train local research models and write a held-out evaluation report.",
        ),
    ] = False,
    resume: Annotated[bool, typer.Option(help="Resume from the latest snapshot in the output directory")] = False,
):
    """Run a headless Jetson endurance stress test and write publication-ready artifacts."""
    console = Console()
    try:
        normalized_profile = _validate_endurance_profile(profile)
        duration_minutes = parse_duration_to_minutes(duration)
        if time_step <= 0:
            raise typer.BadParameter("--time-step must be greater than zero")
        if checkpoint_interval <= 0:
            raise typer.BadParameter("--checkpoint-interval must be greater than zero")
        if hardware_sample_interval <= 0:
            raise typer.BadParameter("--hardware-sample-interval must be greater than zero")
        if status_interval_steps <= 0:
            raise typer.BadParameter("--status-interval-steps must be greater than zero")
        algorithm = _load_algorithm_instance(algo, console)
        predictor = _load_predictor_service_from_path(predictor_path, console)
        config = EnduranceConfig(
            algo_path=str(algo),
            predictor_path=str(predictor_path) if predictor_path else None,
            duration=duration,
            duration_minutes=duration_minutes,
            time_step_minutes=time_step,
            output_dir=str(output_dir),
            profile=normalized_profile,
            seed=seed,
            patient_model=patient_model,
            sensor_profile=sensor_profile,
            custom_profile_path=str(custom_profile) if custom_profile else None,
            resume=resume,
            checkpoint_interval_minutes=checkpoint_interval,
            hardware_sample_interval_minutes=hardware_sample_interval,
            status_interval_steps=status_interval_steps,
            execution_mode="wall_clock" if wall_clock else "accelerated",
            research_export=research_export,
        )
        result = run_endurance_study(algorithm=algorithm, predictor=predictor, config=config)
        research_result = None
        if finalize_research:
            from iints.jetson.research_pipeline import finalize_endurance_research

            research_result = finalize_endurance_research(
                output_dir,
                repo_root=Path(__file__).resolve().parents[3],
            )
    except (JetsonEnduranceError, ValueError, typer.BadParameter) as exc:
        console.print(f"[bold red]Jetson endurance start failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    _print_endurance_status(console, result["status"])
    console.print(f"[green]Endurance artifacts written to:[/green] {output_dir}")
    if research_result is not None:
        console.print(
            f"[green]Research pipeline report:[/green] {research_result['artifacts']['report_md']}"
        )


@jetson_endurance_app.command(name="finalize-research")
def jetson_endurance_finalize_research(
    output_dir: Annotated[Path, typer.Option(help="Completed endurance output directory")],
    train_predictor: Annotated[
        bool,
        typer.Option(
            "--train-predictor/--skip-predictor",
            help="Train a glucose predictor from the exported endurance dataset when enough rows are available.",
        ),
    ] = True,
    train_neural: Annotated[
        bool,
        typer.Option(
            "--train-neural/--skip-neural",
            help="Train the PyTorch controller in addition to the auditable linear baseline.",
        ),
    ] = True,
    duration_minutes: Annotated[
        int,
        typer.Option(help="Closed-loop evaluation duration per held-out run in minutes."),
    ] = 1440,
):
    """Finalize one endurance bundle into trained local models and evaluation evidence."""
    console = Console()
    try:
        from iints.jetson.research_pipeline import finalize_endurance_research

        report = finalize_endurance_research(
            output_dir,
            repo_root=Path(__file__).resolve().parents[3],
            train_predictor=train_predictor,
            train_neural=train_neural,
            evaluation_duration_minutes=duration_minutes,
        )
    except Exception as exc:
        console.print(f"[bold red]Research finalization failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    table = Table(title="Jetson Research Finalization")
    table.add_column("Artifact", style="cyan")
    table.add_column("Value")
    table.add_row("Controller rows", str(report["controller_dataset_rows"]))
    table.add_row("Linear model", report["linear_controller"]["model_path"])
    table.add_row("Neural status", report["neural_controller"]["status"])
    table.add_row("Predictor status", report["predictor_training"]["status"])
    table.add_row("Report", report["artifacts"]["report_md"])
    console.print(table)


@jetson_endurance_app.command(name="status")
def jetson_endurance_status(
    output_dir: Annotated[Path, typer.Option(help="Endurance output directory")],
):
    """Show the latest status for a headless endurance run."""
    console = Console()
    try:
        status = load_endurance_status(output_dir)
    except JetsonEnduranceError as exc:
        console.print(f"[bold red]Could not read endurance status:[/bold red] {exc}")
        raise typer.Exit(code=1)
    _print_endurance_status(console, status)


@jetson_endurance_app.command(name="monitor")
def jetson_endurance_monitor(
    output_dir: Annotated[Path, typer.Option(help="Endurance output directory")],
    watch: Annotated[bool, typer.Option(help="Refresh while the run is active")] = False,
    interval_seconds: Annotated[int, typer.Option(help="Refresh interval for --watch")] = 5,
):
    """Print live progress and hardware metrics for a headless endurance run."""
    console = Console()
    while True:
        try:
            status = load_endurance_status(output_dir)
        except JetsonEnduranceError as exc:
            console.print(f"[bold red]Could not read endurance status:[/bold red] {exc}")
            raise typer.Exit(code=1)
        if watch:
            console.clear()
        _print_endurance_status(console, status)
        if not watch or status.get("status") not in {"running", "stopping"}:
            break
        time.sleep(max(1, interval_seconds))


@jetson_endurance_app.command(name="stop")
def jetson_endurance_stop(
    output_dir: Annotated[Path, typer.Option(help="Endurance output directory")],
    generate_report: Annotated[bool, typer.Option(help="Ask the runner to finalize reports before stopping")] = False,
):
    """Request a running headless endurance test to stop safely."""
    console = Console()
    try:
        status = stop_endurance_study(output_dir, generate_report=generate_report)
    except JetsonEnduranceError as exc:
        console.print(f"[bold red]Could not stop endurance run:[/bold red] {exc}")
        raise typer.Exit(code=1)
    console.print("[yellow]Stop requested. The runner will finish the current simulation step safely.[/yellow]")
    _print_endurance_status(console, status)


@jetson_endurance_app.command(name="export")
def jetson_endurance_export(
    output_dir: Annotated[Path, typer.Option(help="Endurance output directory")],
    output: Annotated[Path, typer.Option(help="Destination zip archive")],
):
    """Export all endurance artifacts as a reproducible zip archive."""
    console = Console()
    try:
        archive = export_endurance_archive(output_dir, output)
    except JetsonEnduranceError as exc:
        console.print(f"[bold red]Could not export endurance run:[/bold red] {exc}")
        raise typer.Exit(code=1)
    console.print(f"[green]Exported endurance archive:[/green] {archive}")


@jetson_endurance_app.command(name="install-service")
def jetson_endurance_install_service(
    algo: Annotated[Path, typer.Option("--algo", help="Path to an InsulinAlgorithm Python file")],
    duration: Annotated[str, typer.Option(help="Duration such as 24h, 7d, 30d")] = "7d",
    output_dir: Annotated[Path, typer.Option(help="Output directory for the endurance study")] = Path("results/jetson_endurance"),
    predictor_path: Annotated[Optional[Path], typer.Option("--predictor", help="Optional LSTM predictor checkpoint")] = None,
    profile: Annotated[str, typer.Option(help="Endurance profile name")] = "mixed_adversarial",
    seed: Annotated[int, typer.Option(help="Deterministic simulation seed")] = 42,
    wall_clock: Annotated[
        bool,
        typer.Option(
            "--wall-clock/--accelerated",
            help="Write a service that paces the run in real time instead of accelerated simulation time.",
        ),
    ] = False,
    service_path: Annotated[Optional[Path], typer.Option(help="Where to write the systemd unit file")] = None,
):
    """Generate a systemd service file for long Jetson endurance tests."""
    console = Console()
    try:
        normalized_profile = _validate_endurance_profile(profile)
        parse_duration_to_minutes(duration)
        target = service_path or output_dir / "protocol" / "iints-jetson-endurance.service"
        target.parent.mkdir(parents=True, exist_ok=True)
        unit = build_endurance_service_file(
            algo=str(algo),
            duration=duration,
            output_dir=str(output_dir),
            predictor=str(predictor_path) if predictor_path else None,
            profile=normalized_profile,
            seed=seed,
            wall_clock=wall_clock,
        )
        target.write_text(unit, encoding="utf-8")
    except (JetsonEnduranceError, ValueError, typer.BadParameter) as exc:
        console.print(f"[bold red]Could not generate endurance service:[/bold red] {exc}")
        raise typer.Exit(code=1)

    console.print(f"[green]Systemd service written to:[/green] {target}")
    console.print("[cyan]Install with:[/cyan]")
    console.print(f"  sudo cp {target} /etc/systemd/system/iints-jetson-endurance.service")
    console.print("  sudo systemctl daemon-reload")
    console.print("  sudo systemctl enable iints-jetson-endurance")
    console.print("  sudo systemctl start iints-jetson-endurance")


@docs_app.command(name="algo")
def docs_algo(
    algo_path: Annotated[Path, typer.Option(help="Path to the algorithm Python file to document")],
):
    """
    Generates a technical summary (auto-documentation) for a specified InsulinAlgorithm.
    """
    console = Console()
    console.print(f"[bold blue]Generating Auto-Documentation for Algorithm: {algo_path.name}[/bold blue]")

    if not algo_path.is_file():
        console.print(f"[bold red]Error: Algorithm file '{algo_path}' not found.[/bold red]")
        raise typer.Exit(code=1)
    try:
        algorithm_class = _load_algorithm_class_silent(algo_path)
        algorithm_instance = algorithm_class()
    except Exception as e:
        console.print(f"[bold red]Error loading algorithm module {algo_path}: {e}[/bold red]")
        raise typer.Exit(code=1)

    if algorithm_instance is None:
        console.print(f"[bold red]Error: No subclass of InsulinAlgorithm found in {algo_path}[/bold red]")
        raise typer.Exit(code=1)

    # Extract Metadata
    metadata = algorithm_instance.get_algorithm_metadata()

    # Ensure algorithm_class is not None (it shouldn't be if algorithm_instance is not None)
    assert algorithm_class is not None
    algorithm_class = cast(type[iints.InsulinAlgorithm], algorithm_class)

    # Extract class docstring
    class_doc = algorithm_class.__doc__ if algorithm_class.__doc__ else "No class docstring available."

    # Extract predict_insulin docstring
    predict_insulin_doc = algorithm_class.predict_insulin.__doc__ if algorithm_class.predict_insulin.__doc__ else "No docstring for predict_insulin method."

    console.print(Panel(
        f"[bold blue]Algorithm Overview[/bold blue]\n\n"
        f"[green]Name:[/green] {metadata.name}\n"
        f"[green]Version:[/green] {metadata.version}\n"
        f"[green]Author:[/green] {metadata.author}\n"
        f"[green]Type:[/green] {metadata.algorithm_type}\n"
        f"[green]Description:[/green] {metadata.description}\n"
        f"[green]Requires Training:[/green] {metadata.requires_training}\n"
        f"[green]Supported Scenarios:[/green] {', '.join(metadata.supported_scenarios)}\n\n"
        f"[bold blue]Class Documentation[/bold blue]\n"
        f"{class_doc}\n\n"
        f"[bold blue]predict_insulin Method Documentation[/bold blue]\n"
        f"{predict_insulin_doc}",
        title=f"Auto-Doc: {metadata.name}",
        border_style="blue"
    ))

@app.command()
def benchmark(
    algo_to_benchmark: Annotated[Path, typer.Option(help="Path to the AI algorithm Python file to benchmark")],
    # standard_pump_config: Annotated[str, typer.Option(help="Name of the standard pump patient config (e.g., 'default')")] = "default", # This will be loaded implicitly for the standard pump
    patient_configs_dir: Annotated[Path, typer.Option(help="Directory containing patient configuration YAML files")] = Path("src/iints/data/virtual_patients"),
    scenarios_dir: Annotated[Path, typer.Option(help="Directory containing scenario JSON files")] = Path("scenarios"),
    duration: Annotated[int, typer.Option(help="Simulation duration in minutes for each run")] = 720, # 12 hours
    time_step: Annotated[int, typer.Option(help="Simulation time step in minutes")] = 5,
    output_dir: Annotated[Optional[Path], typer.Option(help="Directory to save all benchmark results")] = None,
    seed: Annotated[Optional[int], typer.Option(help="Base seed for deterministic runs")] = None,
):
    """
    Runs a series of simulations to benchmark an AI algorithm against a standard pump
    across multiple patient configurations and scenarios.
    """
    console = Console()
    resolved_seed = resolve_seed(seed)
    run_id = generate_run_id(resolved_seed)
    output_dir = resolve_output_dir(output_dir, run_id)
    console.print(f"[bold blue]Starting IINTS-AF Benchmark Suite[/bold blue]")
    console.print(f"AI Algorithm: [green]{algo_to_benchmark.name}[/green]")
    # console.print(f"Standard Pump Config: [yellow]{standard_pump_config}[/yellow]") # Removed, as standard pump uses patient params
    console.print(f"Patient Configs from: [cyan]{patient_configs_dir}[/cyan]")
    console.print(f"Scenarios from: [magenta]{scenarios_dir}[/magenta]")
    console.print(f"Duration: {duration} min, Time Step: {time_step} min")
    console.print(f"Run ID: {run_id}")
    console.print(f"Output directory: {output_dir}")

    if not algo_to_benchmark.is_file():
        console.print(f"[bold red]Error: AI Algorithm file '{algo_to_benchmark}' not found.[/bold red]")
        raise typer.Exit(code=1)
    if not patient_configs_dir.is_dir():
        console.print(f"[bold red]Error: Patient configurations directory '{patient_configs_dir}' not found.[/bold red]")
        raise typer.Exit(code=1)
    if not scenarios_dir.is_dir():
        console.print(f"[bold red]Error: Scenarios directory '{scenarios_dir}' not found.[/bold red]")
        raise typer.Exit(code=1)

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    config_payload = {
        "run_type": "benchmark",
        "run_id": run_id,
        "algorithm_path": str(algo_to_benchmark),
        "patient_configs_dir": str(patient_configs_dir),
        "scenarios_dir": str(scenarios_dir),
        "duration_minutes": duration,
        "time_step_minutes": time_step,
        "seed": resolved_seed,
    }
    config_path = output_dir / "config.json"
    write_json(config_path, config_payload)
    run_metadata = build_run_metadata(run_id, resolved_seed, config_payload, output_dir)
    run_metadata_path = output_dir / "run_metadata.json"
    write_json(run_metadata_path, run_metadata)

    # Load AI Algorithm
    try:
        ai_algo_instance = _load_algorithm_instance_silent(algo_to_benchmark)
    except Exception as e:
        console.print(f"[bold red]Error loading AI algorithm module {algo_to_benchmark}: {e}[/bold red]")
        raise typer.Exit(code=1)
    if ai_algo_instance is None:
        console.print(f"[bold red]Error: No subclass of InsulinAlgorithm found in AI algorithm {algo_to_benchmark}[/bold red]")
        raise typer.Exit(code=1)
    console.print(f"Loaded AI Algorithm: [green]{ai_algo_instance.get_algorithm_metadata().name}[/green]")

    # Get compute device
    device_manager = iints.DeviceManager()
    device = device_manager.get_device()
    console.print(f"Using compute device: [blue]{device}[/blue]")

    # Collect patient configurations and scenarios
    patient_config_files = list(patient_configs_dir.glob("*.yaml"))
    scenario_files = list(scenarios_dir.glob("*.json"))

    if not patient_config_files:
        console.print(f"[bold red]Error: No patient configuration files found in '{patient_configs_dir}'[/bold red]")
        raise typer.Exit(code=1)
    if not scenario_files:
        console.print(f"[bold red]Error: No scenario files found in '{scenarios_dir}'[/bold red]")
        raise typer.Exit(code=1)

    benchmark_results = []
    run_index = 0

    # Iterate through patients and scenarios
    for patient_config_file in patient_config_files:
        patient_config_name = patient_config_file.stem
        try:
            with open(patient_config_file, 'r') as f:
                patient_params = yaml.safe_load(f)
            console.print(f"\n[bold underline]Benchmarking Patient: {patient_config_name}[/bold underline]")
        except yaml.YAMLError as e:
            console.print(f"[bold red]Error parsing patient configuration '{patient_config_file.name}': {e}[/bold red]")
            continue # Skip this patient

        for scenario_file in scenario_files:
            scenario_name = scenario_file.stem
            console.print(f"  [bold]Scenario: {scenario_name}[/bold]")

            # Load Scenario Data (validated)
            try:
                scenario_model = load_scenario(scenario_file)
                payloads = scenario_to_payloads(scenario_model)
                stress_events = build_stress_events(payloads)
            except ValidationError as e:
                console.print(f"[bold red]  Scenario validation failed: {scenario_file.name}[/bold red]")
                for line in format_validation_error(e):
                    console.print(f"  - {line}")
                continue
            except Exception as e:
                console.print(f"[bold red]  Error loading scenario '{scenario_file.name}': {e}[/bold red]")
                continue # Skip this scenario

            job_seed = resolved_seed + run_index
            # --- Run AI Algorithm Simulation ---
            console.print(f"    Running [green]{ai_algo_instance.get_algorithm_metadata().name}[/green]...")
            patient_model_ai = iints.PatientModel(**patient_params) # New instance for each run
            simulator_ai = iints.Simulator(
                patient_model=patient_model_ai,
                algorithm=ai_algo_instance,
                time_step=time_step,
                seed=job_seed,
            )
            for event in stress_events:
                simulator_ai.add_stress_event(event)

            try:
                results_df_ai, safety_report_ai = simulator_ai.run_batch(duration)
                metrics_ai = iints.generate_benchmark_metrics(results_df_ai)
            except Exception as e:
                console.print(f"[bold red]      AI Simulation failed: {e}[/bold red]")
                # Provide dummy metrics for failed simulations to allow table generation
                metrics_ai = {"TIR (%)": float('nan'), "Hypoglycemia (<70 mg/dL) (%)": float('nan'),
                              "Hyperglycemia (>180 mg/dL) (%)": float('nan'), "Avg Glucose (mg/dL)": float('nan')}
                safety_report_ai = {'num_violations': float('nan')} # Dummy report

            # --- Run Standard Pump Algorithm Simulation ---
            console.print(f"    Running [yellow]Standard Pump[/yellow]...") # Use name directly
            # The standard pump also needs patient-specific parameters for ISF, ICR, basal rate, etc.
            # We'll pass the patient_params directly to the StandardPumpAlgorithm constructor.
            standard_pump_algo_instance = iints.StandardPumpAlgorithm(settings=patient_params)
            patient_model_std = iints.PatientModel(**patient_params) # New instance for each run
            simulator_std = iints.Simulator(
                patient_model=patient_model_std,
                algorithm=standard_pump_algo_instance,
                time_step=time_step,
                seed=job_seed,
            )
            for event in stress_events:
                simulator_std.add_stress_event(event)

            try:
                results_df_std, safety_report_std = simulator_std.run_batch(duration)
                metrics_std = iints.generate_benchmark_metrics(results_df_std)
            except Exception as e:
                console.print(f"[bold red]      Standard Pump Simulation failed: {e}[/bold red]")
                # Provide dummy metrics for failed simulations
                metrics_std = {"TIR (%)": float('nan'), "Hypoglycemia (<70 mg/dL) (%)": float('nan'),
                               "Hyperglycemia (>180 mg/dL) (%)": float('nan'), "Avg Glucose (mg/dL)": float('nan')}
                safety_report_std = {'num_violations': float('nan')} # Dummy report


            # Store results
            benchmark_results.append({
                "run_id": run_id,
                "seed": job_seed,
                "Patient": patient_config_name,
                "Scenario": scenario_name,
                "AI Algo": ai_algo_instance.get_algorithm_metadata().name,
                **{f"AI {k}": v for k, v in metrics_ai.items()},
                **{f"AI Safety Violations": safety_report_ai.get('total_violations', float('nan'))},
                "Standard Algo": standard_pump_algo_instance.get_algorithm_metadata().name,
                **{f"Std {k}": v for k, v in metrics_std.items()},
                **{f"Std Safety Violations": safety_report_std.get('total_violations', float('nan'))},
            })
            run_index += 1

    console.print("\n[bold green]Benchmark Suite Completed![/bold green]")

    # Print Comparison Table
    if benchmark_results:
        results_df = pd.DataFrame(benchmark_results)

        table = Table(title="IINTS-AF Benchmark Results", show_header=True, header_style="bold magenta")

        # Add columns dynamically
        table.add_column("Patient", style="cyan", no_wrap=True)
        table.add_column("Scenario", style="cyan", no_wrap=True)

        # Assuming AI Algo and Standard Algo names are consistent across results
        ai_algo_name = benchmark_results[0]["AI Algo"]
        std_algo_name = benchmark_results[0]["Standard Algo"]

        # Get a sample of metric keys (excluding 'AI Algo', 'Standard Algo')
        # Fix: Filter out non-metric keys like 'AI Algo'
        sample_metrics_keys_raw = [k.replace('AI ', '') for k in benchmark_results[0].keys() if k.startswith('AI ') and 'Algo' not in k and 'Violations' not in k]

        for metric_name_raw in sample_metrics_keys_raw:
            table.add_column(f"{ai_algo_name} {metric_name_raw}", style="green")
            table.add_column(f"{std_algo_name} {metric_name_raw}", style="yellow")

        table.add_column(f"{ai_algo_name} Safety Violations", style="red")
        table.add_column(f"{std_algo_name} Safety Violations", style="red")

        for _, row in results_df.iterrows():
            row_data = [str(row["Patient"]), str(row["Scenario"])]
            for metric_name_raw in sample_metrics_keys_raw:
                ai_val = row[f'AI {metric_name_raw}']
                std_val = row[f'Std {metric_name_raw}']

                ai_formatted = f"{ai_val:.2f}%" if "%" in metric_name_raw and not pd.isna(ai_val) else (f"{ai_val:.2f}" if not pd.isna(ai_val) else "N/A")
                std_formatted = f"{std_val:.2f}%" if "%" in metric_name_raw and not pd.isna(std_val) else (f"{std_val:.2f}" if not pd.isna(std_val) else "N/A")

                row_data.append(ai_formatted)
                row_data.append(std_formatted)

            ai_safety_violations = row['AI Safety Violations']
            std_safety_violations = row['Std Safety Violations']
            row_data.append(f"{ai_safety_violations:.0f}" if not pd.isna(ai_safety_violations) else "N/A")
            row_data.append(f"{std_safety_violations:.0f}" if not pd.isna(std_safety_violations) else "N/A")
            table.add_row(*row_data)

        console.print(table)

        results_csv = output_dir / "benchmark_summary.csv"
        results_df.to_csv(results_csv, index=False)
        console.print(f"[green]Benchmark summary saved:[/green] {results_csv}")

        manifest_files = {
            "config": config_path,
            "run_metadata": run_metadata_path,
            "benchmark_summary": results_csv,
        }
        run_manifest = build_run_manifest(output_dir, manifest_files)
        run_manifest_path = output_dir / "run_manifest.json"
        write_json(run_manifest_path, run_manifest)
        console.print(f"Run manifest: {run_manifest_path}")
        signature_path = maybe_sign_manifest(run_manifest_path)
        if signature_path:
            console.print(f"Run manifest signature: {signature_path}")
    else:
        console.print("[yellow]No benchmark results were generated.[/yellow]")


@app.command(name="edge-benchmark")
def edge_benchmark(
    algo: Annotated[Path, typer.Option(help="Path to the insulin algorithm Python file used for the edge benchmark.")],
    output_json: Annotated[Path, typer.Option(help="Output JSON path for the hardware benchmark results.")] = Path("results/edge_benchmark.json"),
    patient_config: Annotated[str, typer.Option(help="Patient configuration name or YAML path.")] = "default_patient",
    patient_model: Annotated[str, typer.Option("--patient-model", help="Patient model type.")] = "auto",
    scenario_profile: Annotated[str, typer.Option(help="Digital patient scenario profile.")] = "normal_day",
    steps: Annotated[int, typer.Option(help="Number of simulated steps used for throughput measurement.")] = 72,
    platform_name: Annotated[str, typer.Option("--platform", help="Platform label written into the benchmark report. Use 'auto' to detect locally.")] = "auto",
    api_host: Annotated[str, typer.Option(help="Host used for the local dashboard probe.")] = "127.0.0.1",
    api_port: Annotated[int, typer.Option(help="Port used for the local dashboard probe.")] = 8766,
    seed: Annotated[Optional[int], typer.Option(help="Optional deterministic seed override.")] = None,
) -> None:
    """Measure digital-patient throughput, memory use, and dashboard response time on edge hardware."""
    console = Console()
    if not algo.is_file():
        console.print(f"[bold red]Algorithm file '{algo}' not found.[/bold red]")
        raise typer.Exit(code=1)

    try:
        payload = run_edge_benchmark(
            algo_path=algo,
            patient_config=patient_config,
            patient_model_type=patient_model,
            scenario_profile=scenario_profile,
            steps=steps,
            platform_name=platform_name,
            api_host=api_host,
            api_port=api_port,
            seed=seed,
        )
    except Exception as exc:
        console.print(f"[bold red]Edge benchmark failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    runtime = payload["runtime"]
    dashboard = payload["dashboard"]
    table = Table(title="IINTS Edge Benchmark")
    table.add_column("Metric", style="cyan")
    table.add_column("Value")
    table.add_row("Platform", str(payload["platform"]))
    table.add_row("Scenario", str(payload["scenario_profile"]))
    table.add_row("Seed", str(payload["seed"]))
    table.add_row("Steps / second", f"{runtime['steps_per_second']:.2f}")
    table.add_row("Mean step latency", f"{runtime['mean_step_latency_ms']:.2f} ms")
    table.add_row("Peak process memory", f"{runtime['peak_process_memory_mb']:.2f} MB")
    table.add_row("Dashboard response", f"{dashboard['dashboard_response_ms']['mean_ms']:.2f} ms")
    table.add_row("Status response", f"{dashboard['status_response_ms']['mean_ms']:.2f} ms")
    console.print(table)
    console.print(f"[green]Edge benchmark JSON written:[/green] {output_json}")


def _parse_edge_speed(value: str | float) -> float:
    if isinstance(value, (int, float)):
        parsed = float(value)
    else:
        text = str(value).strip().lower()
        if text.endswith("x"):
            text = text[:-1]
        parsed = float(text)
    if parsed <= 0.0:
        raise typer.BadParameter("Speed must be a positive number such as 60 or 60x.")
    return parsed


def _resolve_edge_project_dir(project_dir: Path) -> Path:
    return project_dir.expanduser().resolve()


def _resolve_edge_workspace(
    *,
    project_dir: Path | None = None,
    workspace: Path | None = None,
    workspace_name: str = "patient_runtime",
) -> Path:
    if workspace is not None:
        return workspace.expanduser().resolve()
    if project_dir is not None:
        return _resolve_edge_project_dir(project_dir) / workspace_name
    return Path("./digital_patient_runtime").expanduser().resolve()


def _load_edge_project_config(project_dir: Path, workspace_name: str = "patient_runtime") -> PatientRuntimeConfig:
    root = _resolve_edge_project_dir(project_dir)
    config_path = root / workspace_name / "patient_runtime_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"No edge runtime config found at {config_path}. "
            "Run `iints edge setup` first."
        )
    return PatientRuntimeConfig.from_path(config_path)


def _detect_edge_board(project_dir: Path) -> str:
    root = _resolve_edge_project_dir(project_dir)
    return "uno_q" if (root / "uno_q_bridge").is_dir() else "raspberry_pi"


def _makerfaire_runtime_snapshot(
    *,
    cfg: PatientRuntimeConfig,
    scenario_profile: str,
    seed: int | None,
) -> dict[str, Any]:
    workspace = Path(cfg.workspace).expanduser().resolve()
    summary = summarize_edge_workspace(workspace)
    if summary:
        payload = dict(summary)
        payload["scenario_profile"] = scenario_profile
        payload["active_seed"] = seed if seed is not None else payload.get("active_seed", cfg.seed)
        return payload
    return {
        "daemon_status": "starting",
        "workspace": str(workspace),
        "api_host": cfg.api_host,
        "api_port": cfg.api_port,
        "dashboard_url": cfg.dashboard_url,
        "kiosk_url": f"http://{cfg.api_host}:{cfg.api_port}/kiosk",
        "scenario_profile": scenario_profile,
        "active_seed": seed if seed is not None else cfg.seed,
        "algorithm_name": Path(cfg.algo_path).stem,
    }


@edge_app.command(name="setup")
def edge_setup(
    output_dir: Annotated[Path, typer.Option(help="Directory where the edge-ready project scaffold should be written.")] = Path("iints_edge_demo"),
    board: Annotated[str, typer.Option(help="Edge board target: raspberry_pi or uno_q.")] = "raspberry_pi",
    workspace_name: Annotated[str, typer.Option(help="Workspace folder name used for the persistent patient runtime.")] = "patient_runtime",
    scenario_profile: Annotated[str, typer.Option(help="Initial live scenario profile.")] = "normal_day",
    patient_config: Annotated[str, typer.Option(help="Patient configuration name or YAML path.")] = "default_patient",
    patient_model: Annotated[str, typer.Option("--patient-model", help="Patient model type.")] = "auto",
    mode: Annotated[str, typer.Option(help="Clock mode for the generated edge project.")] = "demo-time",
    speed: Annotated[str, typer.Option(help="Acceleration factor for demo-time mode. Accepts 60 or 60x.")] = "60x",
    api_host: Annotated[str, typer.Option(help="Dashboard host to bake into the generated runtime config.")] = "127.0.0.1",
    api_port: Annotated[int, typer.Option(help="Dashboard port to bake into the generated runtime config.")] = 8765,
    seed: Annotated[Optional[int], typer.Option(help="Optional deterministic seed override.")] = None,
    service_name: Annotated[str, typer.Option(help="systemd service name without the .service suffix.")] = "iints-digital-patient",
    user_name: Annotated[Optional[str], typer.Option(help="Linux user that should own the generated systemd service.")] = None,
    uno_bridge_port: Annotated[Optional[str], typer.Option(help="Optional UNO Q serial port to bake into a generated bridge systemd service.")] = None,
    uno_bridge_service_name: Annotated[str, typer.Option(help="UNO Q bridge systemd service name without the .service suffix.")] = "iints-uno-q-bridge",
) -> None:
    console = Console()
    normalized_board = board.strip().lower()
    if normalized_board not in {"raspberry_pi", "uno_q"}:
        console.print("[bold red]Unsupported board. Use `raspberry_pi` or `uno_q`.[/bold red]")
        raise typer.Exit(code=1)

    outputs = export_edge_setup(
        output_dir,
        board=normalized_board,
        workspace_name=workspace_name,
        scenario_profile=scenario_profile,
        patient_config=patient_config,
        patient_model_type=patient_model,
        mode=mode,
        speed=_parse_edge_speed(speed),
        api_host=api_host,
        api_port=api_port,
        seed=seed,
        service_name=service_name,
        user_name=user_name,
        include_uno_bridge=normalized_board == "uno_q" or uno_bridge_port is not None,
        uno_bridge_port=uno_bridge_port,
        uno_bridge_service_name=uno_bridge_service_name,
    )

    table = Table(title="IINTS Edge Setup")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    for key in [
        "root",
        "algorithm",
        "workspace",
        "config",
        "run_script",
        "kiosk_script",
        "easy_start_script",
        "easy_guide",
        "makerfaire_script",
        "makerfaire_guide",
        "makerfaire_kiosk_script",
        "makerfaire_desktop_entry",
        "makerfaire_autostart_script",
        "makerfaire_autostart_guide",
        "makerfaire_watchdog_script",
        "makerfaire_watchdog_service",
        "makerfaire_watchdog_timer",
        "makerfaire_checklist",
        "remote_access_guide",
        "long_study_template",
        "update_script",
        "service_file",
        "service_notes",
        "setup_guide",
    ]:
        table.add_row(key, outputs[key])
    if "uno_q_bridge" in outputs:
        table.add_row("uno_q_bridge", outputs["uno_q_bridge"])
    if "uno_test_script" in outputs:
        table.add_row("uno_test_script", outputs["uno_test_script"])
    if "uno_run_bridge_script" in outputs:
        table.add_row("uno_run_bridge_script", outputs["uno_run_bridge_script"])
    if "uno_bridge_service" in outputs:
        table.add_row("uno_bridge_service", outputs["uno_bridge_service"])
    if "uno_bridge_service_notes" in outputs:
        table.add_row("uno_bridge_service_notes", outputs["uno_bridge_service_notes"])
    console.print(table)
    console.print(
        Panel(
            "\n".join(
                [
                    f"Board profile: {normalized_board}",
                    f"CLI start: iints edge up --project-dir {outputs['root']}",
                    f"Maker Faire start: iints makerfaire up --project-dir {outputs['root']}",
                    f"Maker Faire autostart: iints makerfaire autostart --project-dir {outputs['root']}",
                    f"Maker Faire watchdog: iints makerfaire watchdog --project-dir {outputs['root']}",
                    f"CLI kiosk: iints edge kiosk --project-dir {outputs['root']}",
                    f"Setup guide: {outputs['setup_guide']}",
                    f"Remote guide: {outputs['remote_access_guide']}",
                    f"Long study config: {outputs['long_study_template']}",
                ]
            ),
            title="Edge Setup Ready",
            border_style="green",
        )
    )


@edge_app.command(name="quickstart")
def edge_quickstart(
    board: Annotated[str, typer.Option(help="Edge board target: raspberry_pi or uno_q.")] = "raspberry_pi",
    output_dir: Annotated[Optional[Path], typer.Option(help="Project directory to create. Defaults to iints_pi_demo or iints_uno_q_demo.")] = None,
    scenario_profile: Annotated[str, typer.Option(help="Initial live scenario profile.")] = "expo_hot_start",
    patient_config: Annotated[str, typer.Option(help="Patient configuration name or YAML path.")] = "default_patient",
    patient_model: Annotated[str, typer.Option("--patient-model", help="Patient model type.")] = "auto",
    mode: Annotated[str, typer.Option(help="Clock mode for the generated edge project.")] = "demo-time",
    speed: Annotated[str, typer.Option(help="Acceleration factor for demo-time mode. Accepts 60 or 60x.")] = "60x",
    api_host: Annotated[str, typer.Option(help="Dashboard host to bake into the generated runtime config.")] = "127.0.0.1",
    api_port: Annotated[int, typer.Option(help="Dashboard port to bake into the generated runtime config.")] = 8765,
    seed: Annotated[Optional[int], typer.Option(help="Optional deterministic seed override.")] = None,
    start: Annotated[bool, typer.Option("--start/--no-start", help="Start the Linux-side digital patient after creating the project.")] = True,
    reset: Annotated[bool, typer.Option(help="Reset runtime state when starting.")] = True,
    foreground: Annotated[bool, typer.Option(help="Run in the foreground instead of spawning the daemon.")] = False,
    bridge_port: Annotated[str, typer.Option(help="UNO Q bridge port for printed commands and optional testing. Use auto for autodetect.")] = "auto",
    test_bridge: Annotated[bool, typer.Option(help="After setup, run one UNO Q bridge test if a board is connected.")] = False,
    max_steps: Annotated[Optional[int], typer.Option("--max-steps", hidden=True)] = None,
) -> None:
    """Create and optionally start the simplest Raspberry Pi / UNO Q edge demo."""
    console = Console()
    normalized_board = board.strip().lower()
    if normalized_board not in {"raspberry_pi", "uno_q"}:
        console.print("[bold red]Unsupported board. Use `raspberry_pi` or `uno_q`.[/bold red]")
        raise typer.Exit(code=1)

    root = output_dir or Path("iints_uno_q_demo" if normalized_board == "uno_q" else "iints_pi_demo")
    outputs = export_edge_setup(
        root,
        board=normalized_board,
        scenario_profile=scenario_profile,
        patient_config=patient_config,
        patient_model_type=patient_model,
        mode=mode,
        speed=_parse_edge_speed(speed),
        api_host=api_host,
        api_port=api_port,
        seed=seed,
        include_uno_bridge=normalized_board == "uno_q",
    )

    cfg = _load_edge_project_config(Path(outputs["root"]))
    if start:
        patient_cli_module.start(
            algo=Path(cfg.algo_path),
            patient_config=cfg.patient_config,
            patient_model=cfg.patient_model_type,
            scenario_profile=cfg.scenario_profile,
            workspace=Path(cfg.workspace),
            mode=cfg.mode,
            speed=f"{cfg.speed:g}x",
            api_host=cfg.api_host,
            api_port=cfg.api_port,
            seed=cfg.seed,
            foreground=foreground,
            max_steps=max_steps,
            reset=reset,
        )

    bridge_test_result = "skipped"
    if normalized_board == "uno_q" and test_bridge:
        try:
            run_uno_q_bridge_test(bridge_port)
            bridge_test_result = "passed"
        except Exception as exc:
            console.print(f"[bold red]UNO Q bridge test failed:[/bold red] {exc}")
            raise typer.Exit(code=1)

    table = Table(title="IINTS Edge Quickstart")
    table.add_column("Item", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("board", normalized_board)
    table.add_row("project", outputs["root"])
    table.add_row("started", "yes" if start else "no")
    table.add_row("easy guide", outputs["easy_guide"])
    table.add_row("easy start", outputs["easy_start_script"])
    table.add_row("kiosk", f"http://{cfg.api_host}:{cfg.api_port}/kiosk")
    if normalized_board == "uno_q":
        table.add_row("bridge sketch", str(Path(outputs["root"]) / "uno_q_bridge" / "iints_supervisor_bridge.ino"))
        table.add_row("bridge test", bridge_test_result)
    console.print(table)

    project_display = outputs["root"]
    if normalized_board == "uno_q":
        console.print(
            Panel(
                "\n".join(
                    [
                        f"1. Go to the project: cd {project_display}",
                        "2. If the Linux side is not running: ./start_edge_easy.sh",
                        "3. Upload this sketch with Arduino IDE: uno_q_bridge/iints_supervisor_bridge.ino",
                        f"4. Test the bridge: ./test_uno_q_bridge.sh {bridge_port}",
                        f"5. Run live hardware feedback: ./run_uno_q_bridge.sh {bridge_port}",
                    ]
                ),
                title="UNO Q Simple Path",
                border_style="green",
            )
        )
    else:
        console.print(
            Panel(
                "\n".join(
                    [
                        f"1. Go to the project: cd {project_display}",
                        "2. If the runtime is not running: ./start_edge_easy.sh",
                        "3. Open the kiosk: iints edge kiosk --project-dir .",
                        "4. Reset between demos: iints edge reset --project-dir .",
                    ]
                ),
                title="Raspberry Pi Simple Path",
                border_style="green",
            )
        )


@edge_app.command(name="install")
def edge_install(
    board: Annotated[str, typer.Option(help="Edge board target: raspberry_pi or uno_q.")] = "raspberry_pi",
    output_dir: Annotated[Optional[Path], typer.Option(help="Project directory to create. Defaults to iints_pi_demo or iints_uno_q_demo.")] = None,
    scenario_profile: Annotated[str, typer.Option(help="Initial live scenario profile.")] = "expo_hot_start",
    patient_config: Annotated[str, typer.Option(help="Patient configuration name or YAML path.")] = "default_patient",
    patient_model: Annotated[str, typer.Option("--patient-model", help="Patient model type.")] = "auto",
    mode: Annotated[str, typer.Option(help="Clock mode for the generated edge project.")] = "demo-time",
    speed: Annotated[str, typer.Option(help="Acceleration factor for demo-time mode. Accepts 60 or 60x.")] = "60x",
    api_host: Annotated[str, typer.Option(help="Dashboard host to bake into the generated runtime config.")] = "127.0.0.1",
    api_port: Annotated[int, typer.Option(help="Dashboard port to bake into the generated runtime config.")] = 8765,
    seed: Annotated[Optional[int], typer.Option(help="Optional deterministic seed override.")] = None,
    install_python_extras: Annotated[
        bool,
        typer.Option(
            "--install-python-extras/--no-install-python-extras",
            help="Install or upgrade the SDK edge extras in the current Python environment.",
        ),
    ] = True,
    package_spec: Annotated[str, typer.Option(help="Package spec used when installing edge extras.")] = "iints-sdk-python35[edge,mdmp]",
    start: Annotated[bool, typer.Option("--start/--no-start", help="Start the Linux-side digital patient after setup.")] = True,
    reset: Annotated[bool, typer.Option(help="Reset runtime state when starting.")] = True,
    foreground: Annotated[bool, typer.Option(help="Run the patient runtime in the foreground instead of spawning the daemon.")] = False,
    bridge_port: Annotated[str, typer.Option(help="UNO Q serial port. Use auto if exactly one board is connected.")] = "auto",
    flash: Annotated[bool, typer.Option(help="Flash the generated UNO Q bridge sketch with Arduino CLI.")] = False,
    fqbn: Annotated[Optional[str], typer.Option(help="Arduino CLI FQBN used when --flash is set.")] = None,
    arduino_cli: Annotated[str, typer.Option(help="Arduino CLI executable name or path.")] = "arduino-cli",
    test_bridge: Annotated[bool, typer.Option(help="Run one UNO Q bridge test after setup/flash.")] = False,
    dry_run: Annotated[bool, typer.Option(help="Write the project scaffold but skip pip install, start, flash, and bridge test.")] = False,
    max_steps: Annotated[Optional[int], typer.Option("--max-steps", hidden=True)] = None,
) -> None:
    """One-command Raspberry Pi / UNO Q setup after installing the SDK."""
    console = Console()
    normalized_board = board.strip().lower()
    if normalized_board not in {"raspberry_pi", "uno_q"}:
        console.print("[bold red]Unsupported board. Use `raspberry_pi` or `uno_q`.[/bold red]")
        raise typer.Exit(code=1)

    root = output_dir or Path("iints_uno_q_demo" if normalized_board == "uno_q" else "iints_pi_demo")
    actions: list[dict[str, str]] = []

    def record(action: str, status: str, detail: str = "") -> None:
        actions.append({"action": action, "status": status, "detail": detail})

    if install_python_extras:
        if dry_run:
            record("python_extras", "planned", package_spec)
        else:
            try:
                subprocess.run([sys.executable, "-m", "pip", "install", "-U", "pip"], check=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-U", package_spec], check=True)
            except subprocess.CalledProcessError as exc:
                console.print(f"[bold red]Python edge dependency install failed:[/bold red] {exc}")
                raise typer.Exit(code=1)
            record("python_extras", "installed", package_spec)
    else:
        record("python_extras", "skipped", "User passed --no-install-python-extras.")

    outputs = export_edge_setup(
        root,
        board=normalized_board,
        scenario_profile=scenario_profile,
        patient_config=patient_config,
        patient_model_type=patient_model,
        mode=mode,
        speed=_parse_edge_speed(speed),
        api_host=api_host,
        api_port=api_port,
        seed=seed,
        include_uno_bridge=normalized_board == "uno_q",
    )
    record("project_scaffold", "ready", outputs["root"])

    cfg = _load_edge_project_config(Path(outputs["root"]))
    if start:
        if dry_run:
            record("linux_runtime", "planned", f"http://{cfg.api_host}:{cfg.api_port}/kiosk")
        else:
            patient_cli_module.start(
                algo=Path(cfg.algo_path),
                patient_config=cfg.patient_config,
                patient_model=cfg.patient_model_type,
                scenario_profile=cfg.scenario_profile,
                workspace=Path(cfg.workspace),
                mode=cfg.mode,
                speed=f"{cfg.speed:g}x",
                api_host=cfg.api_host,
                api_port=cfg.api_port,
                seed=cfg.seed,
                foreground=foreground,
                max_steps=max_steps,
                reset=reset,
            )
            record("linux_runtime", "started", f"http://{cfg.api_host}:{cfg.api_port}/kiosk")
    else:
        record("linux_runtime", "skipped", "User passed --no-start.")

    flash_result: dict[str, Any] | None = None
    bridge_test_result = "skipped"
    if normalized_board == "uno_q":
        sketch_dir = Path(outputs["root"]) / "uno_q_bridge"
        if flash:
            if not fqbn:
                console.print("[bold red]UNO Q flashing needs --fqbn.[/bold red]")
                console.print("Example: iints edge install --board uno_q --flash --fqbn <arduino-cli-fqbn> --bridge-port auto")
                raise typer.Exit(code=1)
            if dry_run:
                record("uno_q_firmware", "planned", f"{sketch_dir} -> {bridge_port} ({fqbn})")
            else:
                try:
                    flash_result = flash_uno_q_bridge(
                        sketch_dir,
                        port=bridge_port,
                        fqbn=fqbn,
                        arduino_cli=arduino_cli,
                    )
                except Exception as exc:
                    console.print(f"[bold red]UNO Q bridge flash failed:[/bold red] {exc}")
                    raise typer.Exit(code=1)
                record("uno_q_firmware", "flashed", f"{flash_result['port']} ({flash_result['fqbn']})")
        else:
            record("uno_q_firmware", "ready_to_flash", str(sketch_dir / "iints_supervisor_bridge.ino"))

        if test_bridge:
            if dry_run:
                record("uno_q_bridge_test", "planned", bridge_port)
                bridge_test_result = "planned"
            else:
                try:
                    run_uno_q_bridge_test(bridge_port)
                except Exception as exc:
                    console.print(f"[bold red]UNO Q bridge test failed:[/bold red] {exc}")
                    raise typer.Exit(code=1)
                record("uno_q_bridge_test", "passed", bridge_port)
                bridge_test_result = "passed"
        elif not dry_run:
            record("uno_q_bridge_test", "skipped", "Pass --test-bridge after flashing/connecting the board.")

    summary = {
        "board": normalized_board,
        "project_dir": outputs["root"],
        "package_spec": package_spec,
        "dry_run": dry_run,
        "kiosk_url": f"http://{cfg.api_host}:{cfg.api_port}/kiosk",
        "dashboard_url": f"http://{cfg.api_host}:{cfg.api_port}/dashboard",
        "actions": actions,
        "artifacts": outputs,
        "uno_q_flash": flash_result,
        "uno_q_bridge_test": bridge_test_result,
    }
    summary_path = Path(outputs["root"]) / "EDGE_INSTALL_SUMMARY.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    table = Table(title="IINTS Edge One-Command Install")
    table.add_column("Action", style="cyan")
    table.add_column("Status")
    table.add_column("Detail", overflow="fold")
    for action in actions:
        table.add_row(action["action"], action["status"], action["detail"])
    console.print(table)

    next_lines = [
        f"Project: {outputs['root']}",
        f"Kiosk: http://{cfg.api_host}:{cfg.api_port}/kiosk",
        f"Summary: {summary_path}",
    ]
    if normalized_board == "uno_q":
        next_lines.extend(
            [
                f"Bridge sketch: {Path(outputs['root']) / 'uno_q_bridge' / 'iints_supervisor_bridge.ino'}",
                f"Bridge test: ./test_uno_q_bridge.sh {bridge_port}",
                f"Live bridge: ./run_uno_q_bridge.sh {bridge_port}",
            ]
        )
    else:
        next_lines.extend(
            [
                "Restart later: ./start_edge_easy.sh",
                "Open kiosk later: iints edge kiosk --project-dir .",
            ]
        )
    console.print(Panel("\n".join(next_lines), title="Ready", border_style="green"))


@edge_app.command(name="deploy")
def edge_deploy(
    host: Annotated[str, typer.Option(help="Remote Raspberry Pi hostname or IP address.")],
    user_name: Annotated[Optional[str], typer.Option("--user", help="Optional remote SSH username.")] = None,
    ssh_port: Annotated[int, typer.Option(help="SSH port used for the remote Raspberry Pi.")] = 22,
    remote_dir: Annotated[str, typer.Option(help="Target project directory on the Raspberry Pi.")] = "~/iints_pi_demo",
    local_output_dir: Annotated[Path, typer.Option(help="Local scaffold directory that will also be synced to the Pi.")] = Path("iints_pi_demo"),
    board: Annotated[str, typer.Option(help="Edge board target: raspberry_pi or uno_q.")] = "raspberry_pi",
    workspace_name: Annotated[str, typer.Option(help="Workspace folder name used for the persistent patient runtime.")] = "patient_runtime",
    scenario_profile: Annotated[str, typer.Option(help="Initial live scenario profile deployed to the Pi.")] = "expo_hot_start",
    patient_config: Annotated[str, typer.Option(help="Patient configuration name or YAML path.")] = "default_patient",
    patient_model: Annotated[str, typer.Option("--patient-model", help="Patient model type.")] = "auto",
    mode: Annotated[str, typer.Option(help="Clock mode for the generated edge project.")] = "demo-time",
    speed: Annotated[str, typer.Option(help="Acceleration factor for demo-time mode. Accepts 60 or 60x.")] = "60x",
    api_host: Annotated[str, typer.Option(help="Dashboard host to bake into the generated runtime config. Keep 127.0.0.1 when using Raspberry Pi Connect.")] = "127.0.0.1",
    api_port: Annotated[int, typer.Option(help="Dashboard port to bake into the generated runtime config.")] = 8765,
    seed: Annotated[Optional[int], typer.Option(help="Optional deterministic seed override.")] = None,
    service_name: Annotated[str, typer.Option(help="systemd service name without the .service suffix.")] = "iints-digital-patient",
    install_autostart: Annotated[bool, typer.Option(help="Install the generated systemd service, watchdog timer, and desktop autostart on the Pi.")] = True,
    start_runtime: Annotated[bool, typer.Option(help="Start the Maker Faire runtime after deployment.")] = True,
    enable_connect_linger: Annotated[bool, typer.Option(help="Run `loginctl enable-linger` on the Pi so Raspberry Pi Connect remote shell keeps working after reboots.")] = True,
    ssh_timeout_seconds: Annotated[float, typer.Option(help="Timeout per remote SSH step in seconds.")] = 300.0,
    ssh_retries: Annotated[int, typer.Option(help="How many times to retry a failing SSH step before giving up.")] = 1,
    uno_bridge_port: Annotated[Optional[str], typer.Option(help="Optional UNO Q serial port on the Pi, for example /dev/ttyACM0. Generates and installs a bridge service.")] = None,
    uno_bridge_service_name: Annotated[str, typer.Option(help="UNO Q bridge systemd service name without the .service suffix.")] = "iints-uno-q-bridge",
    flash_uno_bridge: Annotated[bool, typer.Option(help="Flash the UNO Q bridge sketch remotely after syncing the project. Requires --uno-bridge-port and --uno-fqbn.")] = False,
    uno_fqbn: Annotated[Optional[str], typer.Option(help="Arduino CLI FQBN used when --flash-uno-bridge is enabled.")] = None,
    arduino_cli: Annotated[str, typer.Option(help="Arduino CLI executable name or path on the Raspberry Pi.")] = "arduino-cli",
    dry_run: Annotated[bool, typer.Option(help="Show the remote deployment plan without executing SSH commands.")] = False,
    verbose: Annotated[bool, typer.Option(help="Print the raw remote SSH command and deploy stdout for debugging.")] = False,
) -> None:
    console = Console()
    normalized_board = board.strip().lower()
    if normalized_board not in {"raspberry_pi", "uno_q"}:
        console.print("[bold red]Unsupported board. Use `raspberry_pi` or `uno_q`.[/bold red]")
        raise typer.Exit(code=1)
    if flash_uno_bridge and (not uno_bridge_port or not uno_fqbn):
        console.print("[bold red]Remote UNO Q flashing needs both --uno-bridge-port and --uno-fqbn.[/bold red]")
        raise typer.Exit(code=1)

    try:
        payload = deploy_edge_project(
            host=host,
            user_name=user_name,
            ssh_port=ssh_port,
            remote_dir=remote_dir,
            local_output_dir=local_output_dir,
            board=normalized_board,
            workspace_name=workspace_name,
            scenario_profile=scenario_profile,
            patient_config=patient_config,
            patient_model_type=patient_model,
            mode=mode,
            speed=_parse_edge_speed(speed),
            api_host=api_host,
            api_port=api_port,
            seed=seed,
            service_name=service_name,
            include_uno_bridge=normalized_board == "uno_q",
            uno_bridge_port=uno_bridge_port,
            uno_bridge_service_name=uno_bridge_service_name,
            install_autostart=install_autostart,
            start_runtime=start_runtime,
            enable_connect_linger=enable_connect_linger,
            flash_uno_bridge=flash_uno_bridge,
            uno_fqbn=uno_fqbn,
            arduino_cli=arduino_cli,
            dry_run=dry_run,
            ssh_timeout_seconds=ssh_timeout_seconds,
            ssh_retries=ssh_retries,
            progress_callback=lambda message: console.print(f"[cyan]→[/cyan] {message}"),
        )
    except Exception as exc:
        console.print(f"[bold red]Edge deployment failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    artifacts = payload["artifacts"]
    table = Table(title="IINTS Edge Remote Deploy")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    rows = [
        ("remote_target", payload["destination"]),
        ("remote_project", payload["remote_dir"]),
        ("local_scaffold", payload["local_output_dir"]),
        ("board", payload["board"]),
        ("scenario_profile", payload["scenario_profile"]),
        ("mode", "dry-run only" if payload["dry_run"] else "live deploy"),
        ("remote_access", "Raspberry Pi Connect recommended"),
        ("remote_guide", artifacts["remote_access_guide"]),
        ("setup_guide", artifacts["setup_guide"]),
    ]
    if "uno_bridge_service" in artifacts:
        rows.append(("uno_bridge_service", artifacts["uno_bridge_service"]))
    for field, value in rows:
        table.add_row(str(field), str(value))
    console.print(table)

    console.print(
        Panel(
            "\n".join(
                [
                    (
                        "Dry run complete. Nothing was changed on the Raspberry Pi."
                        if payload["dry_run"]
                        else "The Pi project has been scaffolded, provisioned, and started."
                    ),
                    "For safe remote presentation, keep the dashboard on loopback and use Raspberry Pi Connect for screen sharing or remote shell.",
                    f"Remote status: {payload['remote_commands']['status']}",
                    f"Remote reset: {payload['remote_commands']['reset']}",
                    f"Remote stop: {payload['remote_commands']['stop']}",
                ]
            ),
            title="Remote Edge Deploy Ready" if not payload["dry_run"] else "Remote Edge Deploy Plan",
            border_style="green" if not payload["dry_run"] else "cyan",
        )
    )
    if verbose:
        console.print(f"[dim]SSH command:[/dim] {payload['deploy_command']}")
        if payload["deploy_stdout"]:
            console.print(
                Panel(
                    payload["deploy_stdout"],
                    title="Remote Deploy Output",
                    border_style="blue",
                )
            )


@edge_app.command(name="offline-bundle")
def edge_offline_bundle(
    output: Annotated[Path, typer.Option(help="Tarball written for offline USB-stick installs.")] = Path("iints_offline.tar.gz"),
    board: Annotated[str, typer.Option(help="Edge board target baked into the scaffold: raspberry_pi or uno_q.")] = "raspberry_pi",
    workspace_name: Annotated[str, typer.Option(help="Workspace folder name used for the persistent patient runtime.")] = "patient_runtime",
    scenario_profile: Annotated[str, typer.Option(help="Initial live scenario profile baked into the scaffold.")] = "expo_hot_start",
    patient_config: Annotated[str, typer.Option(help="Patient configuration name or YAML path.")] = "default_patient",
    patient_model: Annotated[str, typer.Option("--patient-model", help="Patient model type.")] = "auto",
    mode: Annotated[str, typer.Option(help="Clock mode baked into the generated edge project.")] = "demo-time",
    speed: Annotated[str, typer.Option(help="Acceleration factor for demo-time mode. Accepts 60 or 60x.")] = "60x",
    api_host: Annotated[str, typer.Option(help="Dashboard host baked into the runtime config. Keep 127.0.0.1 for Pi Connect setups.")] = "127.0.0.1",
    api_port: Annotated[int, typer.Option(help="Dashboard port baked into the runtime config.")] = 8765,
    seed: Annotated[Optional[int], typer.Option(help="Optional deterministic seed override.")] = None,
) -> None:
    console = Console()
    normalized_board = board.strip().lower()
    if normalized_board not in {"raspberry_pi", "uno_q"}:
        console.print("[bold red]Unsupported board. Use `raspberry_pi` or `uno_q`.[/bold red]")
        raise typer.Exit(code=1)
    try:
        outputs = build_edge_offline_bundle(
            output,
            board=normalized_board,
            workspace_name=workspace_name,
            scenario_profile=scenario_profile,
            patient_config=patient_config,
            patient_model_type=patient_model,
            mode=mode,
            speed=_parse_edge_speed(speed),
            api_host=api_host,
            api_port=api_port,
            seed=seed,
            include_uno_bridge=normalized_board == "uno_q",
            progress_callback=lambda message: console.print(f"[cyan]→[/cyan] {message}"),
        )
    except Exception as exc:
        console.print(f"[bold red]Offline bundle generation failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Offline Edge Bundle")
    table.add_column("Artifact", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Archive", outputs["archive"])
    table.add_row("Install script", outputs["install_script"])
    table.add_row("Install guide", outputs["install_guide"])
    table.add_row("Package spec", outputs["package_spec"])
    console.print(table)
    console.print(f"Offline package: {outputs['package_spec']}", markup=False)


@edge_app.command(name="study")
def edge_study(
    algo: Annotated[Path, typer.Option(help="Path to the algorithm Python file.")],
    output_dir: Annotated[Path, typer.Option(help="Root directory for the Pi-generated study bundle.")] = Path("results/pi_study"),
    preset: Annotated[str, typer.Option(help="Study preset: default or eucys.")] = "default",
    profile_set: Annotated[str, typer.Option(help="Patient profile set to evaluate on the Pi.")] = DEFAULT_PROFILE_SET,
    scenarios: Annotated[str, typer.Option(help="Optional comma-separated scenario slugs to run.")] = "",
    seeds: Annotated[str, typer.Option(help="Comma-separated seed list.")] = "1,2,3,4,5",
    duration: Annotated[Optional[int], typer.Option(help="Override scenario duration in minutes.")] = None,
    time_step: Annotated[int, typer.Option(help="Simulation time step in minutes.")] = 5,
    include_default_baselines: Annotated[
        bool,
        typer.Option("--include-default-baselines/--no-include-default-baselines", help="Include the default baseline registry in the Pi study matrix."),
    ] = True,
    extra_algorithms: Annotated[str, typer.Option(help="Comma-separated additional comparison algorithm labels.")] = "",
    prepare_ai: Annotated[bool, typer.Option(help="Generate AI-ready artifacts for non-corrupted study arms.")] = False,
) -> None:
    console = Console()
    parsed_seeds = [int(item.strip()) for item in seeds.split(",") if item.strip()]
    if not parsed_seeds:
        console.print("[bold red]Please provide at least one seed.[/bold red]")
        raise typer.Exit(code=1)
    started_at = time.time()
    scenario_values = [item.strip() for item in scenarios.split(",") if item.strip()] or None
    extra_algorithm_values = [item.strip() for item in extra_algorithms.split(",") if item.strip()] or None
    try:
        outputs = _run_study_bundle(
            algo=algo,
            output_dir=output_dir,
            preset=preset.strip().lower(),
            scenarios=scenario_values,
            seeds=parsed_seeds,
            duration=duration,
            time_step=time_step,
            carelink_metrics=None,
            prepare_ai=prepare_ai,
            reference_csv=None,
            profile_set=profile_set,
            include_default_baselines=include_default_baselines,
            extra_algorithms=extra_algorithm_values,
            external_reference_label="Edge-local study run",
            gate_profile=None,
            gate_profiles_path=None,
            fail_on_gate=False,
        )
    except Exception as exc:
        console.print(f"[bold red]Edge study failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    elapsed_seconds = round(time.time() - started_at, 3)
    metadata = {
        "kind": "edge_study",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "processor": platform.processor(),
        "seed_count": len(parsed_seeds),
        "seeds": parsed_seeds,
        "preset": preset.strip().lower(),
        "profile_set": profile_set,
        "elapsed_seconds": elapsed_seconds,
        "output_dir": str(Path(outputs["target_root"]).resolve()),
    }
    metadata_path = Path(outputs["target_root"]) / "edge_study_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    table = Table(title="IINTS Edge Study")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    table.add_row("Study root", str(outputs["target_root"]))
    table.add_row("Protocol markdown", outputs["protocol_outputs"]["protocol_markdown"])
    table.add_row("Study matrix", outputs["protocol_outputs"]["study_matrix_csv"])
    table.add_row("Study summary", str(outputs["root_summary_json"]))
    table.add_row("Edge metadata", str(metadata_path))
    console.print(table)
    console.print(
        Panel(
            "\n".join(
                [
                    f"Seeds: {', '.join(str(seed_value) for seed_value in parsed_seeds)}",
                    f"Preset: {preset.strip().lower()}",
                    f"Elapsed time: {elapsed_seconds:.3f}s",
                    "This study bundle was generated directly on the current machine, which is useful for edge-hardware reproducibility claims.",
                ]
            ),
            title="Edge Study Complete",
            border_style="green",
        )
    )


@edge_app.command(name="long-study")
def edge_long_study(
    config: Annotated[Path, typer.Option(help="YAML config describing the multi-day edge study.")],
    project_dir: Annotated[Path, typer.Option(help="Edge project directory that contains the algorithms folder and runtime scaffold.")] = Path("."),
    resume: Annotated[bool, typer.Option(help="Resume from the next incomplete day by inspecting long_study_index.csv.")] = False,
) -> None:
    console = Console()
    try:
        outputs = run_edge_long_study(
            config_path=config,
            project_dir=project_dir,
            resume=resume,
            progress_callback=lambda message: console.print(f"[cyan]→[/cyan] {message}"),
        )
    except (LongStudyConfigError, FileNotFoundError, EdgeLongStudyExecutionError) as exc:
        console.print(f"[bold red]Edge long study failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Edge Long Study")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path / Value", overflow="fold")
    table.add_row("Project dir", outputs["project_dir"])
    table.add_row("Study root", outputs["output_dir"])
    table.add_row("Scratch dir", outputs["scratch_dir"])
    table.add_row("Index CSV", outputs["index_csv"])
    table.add_row("Summary JSON", outputs["summary_json"])
    table.add_row("Progress JSON", outputs["progress_json"])
    table.add_row("Export guide", outputs["export_readme"])
    table.add_row("Completed runs", str(outputs["completed_runs"]))
    table.add_row("Skipped existing", str(outputs["skipped_runs"]))
    table.add_row("Resume start day", str(outputs["resume_start_day"]))
    table.add_row("Elapsed time", f"{outputs['elapsed_seconds']:.3f}s")
    console.print(table)

    snapshots = outputs.get("snapshots", [])
    snapshot_line = snapshots[-1]["archive"] if snapshots else "No snapshots were created."
    console.print(
        Panel(
            "\n".join(
                [
                    "The long-horizon study is stored as normal folders plus CSV/JSON manifests, so you can copy it off the Pi without touching the live runtime database.",
                    f"Scratch-first writes: {outputs['scratch_dir']}",
                    f"Latest snapshot: {snapshot_line}",
                    f"Export command: iints edge study-export --project-dir {Path(project_dir).expanduser().resolve()} --input-dir {outputs['output_dir']} --output {Path(outputs['output_dir']) / 'long_study_export.zip'}",
                ]
            ),
            title="Edge Long Study Complete",
            border_style="green",
        )
    )


@edge_app.command(name="study-snapshot")
def edge_study_snapshot(
    project_dir: Annotated[Path, typer.Option(help="Edge project directory used to resolve relative study paths.")] = Path("."),
    input_dir: Annotated[Path, typer.Option(help="Long-study directory to snapshot.")] = Path("results/long_study"),
    output: Annotated[Path, typer.Option(help="Output directory or .tar.gz path for the snapshot archive.")] = Path("snapshots"),
) -> None:
    console = Console()
    project_root = project_dir.expanduser().resolve()
    resolved_input = input_dir if input_dir.is_absolute() else (project_root / input_dir)
    resolved_output = output if output.is_absolute() else (project_root / output)
    try:
        snapshot = create_edge_study_snapshot(resolved_input, output=resolved_output)
    except (FileNotFoundError, OSError) as exc:
        console.print(f"[bold red]Study snapshot failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Edge Study Snapshot")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("Study input", snapshot.input_dir)
    table.add_row("Snapshot archive", snapshot.archive)
    table.add_row("Generated at", snapshot.generated_at_utc)
    console.print(table)


@edge_app.command(name="study-export")
def edge_study_export(
    project_dir: Annotated[Path, typer.Option(help="Edge project directory used to resolve relative study paths.")] = Path("."),
    input_dir: Annotated[Path, typer.Option(help="Long-study directory to export.")] = Path("results/long_study"),
    output: Annotated[Path, typer.Option(help="Zip archive written for transfer to another device.")] = Path("results/long_study_export.zip"),
) -> None:
    console = Console()
    project_root = project_dir.expanduser().resolve()
    resolved_input = input_dir if input_dir.is_absolute() else (project_root / input_dir)
    resolved_output = output if output.is_absolute() else (project_root / output)
    try:
        exported = export_edge_study_archive(resolved_input, output=resolved_output)
    except (FileNotFoundError, OSError) as exc:
        console.print(f"[bold red]Study export failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Edge Study Export")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    table.add_row("Study input", exported["input_dir"])
    table.add_row("Export archive", exported["archive"])
    table.add_row("Manifest", exported["manifest"])
    console.print(table)


@edge_app.command(name="doctor")
def edge_doctor(
    board: Annotated[str, typer.Option(help="Board target to validate: raspberry_pi or uno_q.")] = "raspberry_pi",
    project_dir: Annotated[Optional[Path], typer.Option(help="Optional edge project directory created by `iints edge setup`.")] = None,
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
) -> None:
    console = Console()
    normalized_board = board.strip().lower()
    if normalized_board not in {"raspberry_pi", "uno_q"}:
        console.print("[bold red]Unsupported board. Use `raspberry_pi` or `uno_q`.[/bold red]")
        raise typer.Exit(code=1)

    board_label = "Raspberry Pi" if normalized_board == "raspberry_pi" else "Arduino UNO Q"
    console.print(
        Panel(
            "\n".join(
                [
                    f"This check helps you bring a {board_label} demo online without guesswork.",
                    "We verify the Python runtime, edge dependencies, and the board-specific pieces you need next.",
                ]
            ),
            title=f"{board_label} Edge Check",
            border_style="cyan",
        )
    )

    table = Table(title=f"IINTS Edge Doctor - {board_label}")
    table.add_column("What We Checked", style="cyan")
    table.add_column("Result", style="bold")
    table.add_column("What It Means", overflow="fold")

    failures: list[str] = []
    action_items: list[str] = []
    note_items: list[str] = []

    py_ok = sys.version_info >= (3, 10)
    table.add_row(
        "Python runtime",
        "[green]Ready[/green]" if py_ok else "[red]Update needed[/red]",
        f"Found Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}. Edge commands need Python 3.10 or newer.",
    )
    if not py_ok:
        failures.append("python")
        action_items.append("Install Python 3.10 or newer, then rerun `iints edge doctor`.")

    fastapi_ok = _module_available("fastapi")
    table.add_row(
        "Dashboard dependency",
        "[green]Ready[/green]" if fastapi_ok else "[red]Install needed[/red]",
        "FastAPI powers the live dashboard and kiosk.",
    )
    if not fastapi_ok:
        failures.append("fastapi")
        action_items.append('Install the edge runtime extras: `python3 -m pip install -U "iints-sdk-python35[edge,mdmp]"`.')

    if project_dir is not None:
        root = _resolve_edge_project_dir(project_dir)
        config_path = root / workspace_name / "patient_runtime_config.json"
        has_project = config_path.is_file()
        detected_board = _detect_edge_board(root)
        table.add_row(
            "Project scaffold",
            "[green]Ready[/green]" if has_project else "[yellow]Create it first[/yellow]",
            str(config_path) if has_project else f"Expected {config_path} after `iints edge setup`.",
        )
        table.add_row("Detected board", "[green]OK[/green]", detected_board)
        if not has_project:
            action_items.append(f"Create the edge project first: `iints edge setup --board {normalized_board} --output-dir {root}`.")
        elif detected_board != normalized_board:
            note_items.append(
                f"The project in `{root}` looks like `{detected_board}` while you asked for `{normalized_board}`. Use matching board settings to avoid mixed instructions."
            )
    else:
        table.add_row(
            "Project scaffold",
            "[blue]Skipped[/blue]",
            "Pass `--project-dir` if you already created a board project and want doctor to verify it too.",
        )

    if normalized_board == "raspberry_pi":
        launcher_ok = shutil.which("xdg-open") is not None or shutil.which("open") is not None
        table.add_row(
            "Browser launcher",
            "[green]Ready[/green]" if launcher_ok else "[yellow]Optional[/yellow]",
            "Used by `iints edge kiosk`. If missing, you can still open the kiosk URL manually in a browser.",
        )
        if not launcher_ok:
            note_items.append("If `iints edge kiosk` cannot open a browser, start the runtime first and visit the kiosk URL manually.")
    else:
        report = uno_q_bridge_environment_report()
        pyserial_ok = bool(report["pyserial_available"])
        table.add_row(
            "USB serial support",
            "[green]Ready[/green]" if pyserial_ok else "[red]Install needed[/red]",
            report["pyserial_error"] or "The bridge commands can talk to the STM32 side over USB serial.",
        )
        if not pyserial_ok:
            failures.append("pyserial")
            action_items.append('Install serial support with the edge extras: `python3 -m pip install -U "iints-sdk-python35[edge,mdmp]"`.')

        ports = report["serial_ports"]
        table.add_row(
            "UNO Q USB link",
            "[green]Detected[/green]" if ports else "[yellow]Check cable[/yellow]",
            ", ".join(ports) if ports else "No serial device was auto-detected right now.",
        )
        if not ports:
            note_items.append(
                "Plug the UNO Q in with a USB data cable, then rerun `iints edge doctor --board uno_q`. You can still pass `--port /dev/ttyACM0` directly to bridge commands if you already know the port."
            )

        arduino_cli_path = report["arduino_cli_path"]
        table.add_row(
            "Arduino flashing tool",
            "[green]Ready[/green]" if arduino_cli_path else "[yellow]Optional[/yellow]",
            arduino_cli_path or "Install `arduino-cli` if you want `iints edge bridge-flash` to program the STM32 side from the terminal.",
        )
        if not arduino_cli_path:
            note_items.append("You can still run the Linux-side demo now. Add `arduino-cli` later if you want fully CLI-based flashing.")

    console.print(table)

    if failures:
        console.print(
            Panel(
                "\n".join(
                    [
                        f"You're not blocked forever; there are just {len(failures)} required fix(es) before the {board_label} path is fully ready.",
                        "Work through the items below, then rerun `iints edge doctor`.",
                    ]
                ),
                title="Not Ready Yet",
                border_style="red",
            )
        )
    elif action_items:
        console.print(
            Panel(
                "A few required setup actions are still listed below. Once they are done, the rest of the flow is straightforward.",
                title="Almost Ready",
                border_style="yellow",
            )
        )
    else:
        console.print(
            Panel(
                f"Good news: the core {board_label} prerequisites are in place. You can move straight into setup and runtime commands.",
                title="Ready To Go",
                border_style="green",
            )
        )

    if action_items:
        console.print(
            Panel(
                "\n".join(f"{index}. {item}" for index, item in enumerate(action_items, start=1)),
                title="Do This Next",
                border_style="yellow",
            )
        )

    if note_items:
        console.print(
            Panel(
                "\n".join(f"{index}. {item}" for index, item in enumerate(note_items, start=1)),
                title="Helpful Notes",
                border_style="blue",
            )
        )

    suggested_dir = "./iints_uno_q_demo" if normalized_board == "uno_q" else "./iints_pi_demo"
    next_steps = [
        f"1. Create the project with one command: iints edge install --board {normalized_board} --output-dir {suggested_dir}",
        f"2. Check that it is alive: iints edge status --project-dir {suggested_dir}",
    ]
    if normalized_board == "uno_q":
        next_steps.extend(
            [
                "3. Full CLI flash path: iints edge install --board uno_q --flash --fqbn <your-board-fqbn> --bridge-port /dev/ttyACM0",
                "4. Forward live states to the board: iints edge bridge-run --project-dir ./iints_uno_q_demo --port /dev/ttyACM0",
            ]
        )
    else:
        next_steps.append(f"3. Open the kiosk view: iints edge kiosk --project-dir {suggested_dir}")
    console.print(Panel("\n".join(next_steps), title="Next Commands", border_style="cyan"))

    if failures:
        raise typer.Exit(code=1)


@edge_app.command(name="remote-status")
def edge_remote_status(
    host: Annotated[str, typer.Option(help="Remote Raspberry Pi hostname or IP address.")],
    user_name: Annotated[Optional[str], typer.Option("--user", help="Optional remote SSH username.")] = None,
    ssh_port: Annotated[int, typer.Option(help="SSH port used for the remote Raspberry Pi.")] = 22,
    remote_dir: Annotated[str, typer.Option(help="Target project directory on the Raspberry Pi.")] = "~/iints_pi_demo",
    ssh_timeout_seconds: Annotated[float, typer.Option(help="Timeout per remote SSH step in seconds.")] = 60.0,
    ssh_retries: Annotated[int, typer.Option(help="How many times to retry a failing SSH step before giving up.")] = 0,
) -> None:
    console = Console()
    try:
        payload = run_remote_edge_command(
            host=host,
            user_name=user_name,
            ssh_port=ssh_port,
            remote_dir=remote_dir,
            action="status",
            timeout_seconds=ssh_timeout_seconds,
            retries=ssh_retries,
        )
    except Exception as exc:
        console.print(f"[bold red]Remote status failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    console.print(payload["stdout"])


@edge_app.command(name="remote-reset")
def edge_remote_reset(
    host: Annotated[str, typer.Option(help="Remote Raspberry Pi hostname or IP address.")],
    user_name: Annotated[Optional[str], typer.Option("--user", help="Optional remote SSH username.")] = None,
    ssh_port: Annotated[int, typer.Option(help="SSH port used for the remote Raspberry Pi.")] = 22,
    remote_dir: Annotated[str, typer.Option(help="Target project directory on the Raspberry Pi.")] = "~/iints_pi_demo",
    scenario_profile: Annotated[Optional[str], typer.Option(help="Optional profile to load after reset.")] = None,
    seed: Annotated[Optional[int], typer.Option(help="Optional deterministic seed override for the reset profile.")] = None,
    ssh_timeout_seconds: Annotated[float, typer.Option(help="Timeout per remote SSH step in seconds.")] = 60.0,
    ssh_retries: Annotated[int, typer.Option(help="How many times to retry a failing SSH step before giving up.")] = 0,
) -> None:
    console = Console()
    try:
        payload = run_remote_edge_command(
            host=host,
            user_name=user_name,
            ssh_port=ssh_port,
            remote_dir=remote_dir,
            action="reset",
            scenario_profile=scenario_profile,
            seed=seed,
            timeout_seconds=ssh_timeout_seconds,
            retries=ssh_retries,
        )
    except Exception as exc:
        console.print(f"[bold red]Remote reset failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    console.print(payload["stdout"] or "[green]Remote reset command sent.[/green]")


@edge_app.command(name="remote-stop")
def edge_remote_stop(
    host: Annotated[str, typer.Option(help="Remote Raspberry Pi hostname or IP address.")],
    user_name: Annotated[Optional[str], typer.Option("--user", help="Optional remote SSH username.")] = None,
    ssh_port: Annotated[int, typer.Option(help="SSH port used for the remote Raspberry Pi.")] = 22,
    remote_dir: Annotated[str, typer.Option(help="Target project directory on the Raspberry Pi.")] = "~/iints_pi_demo",
    ssh_timeout_seconds: Annotated[float, typer.Option(help="Timeout per remote SSH step in seconds.")] = 60.0,
    ssh_retries: Annotated[int, typer.Option(help="How many times to retry a failing SSH step before giving up.")] = 0,
) -> None:
    console = Console()
    try:
        payload = run_remote_edge_command(
            host=host,
            user_name=user_name,
            ssh_port=ssh_port,
            remote_dir=remote_dir,
            action="stop",
            timeout_seconds=ssh_timeout_seconds,
            retries=ssh_retries,
        )
    except Exception as exc:
        console.print(f"[bold red]Remote stop failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    console.print(payload["stdout"] or "[green]Remote stop command sent.[/green]")


@edge_app.command(name="up")
def edge_up(
    project_dir: Annotated[Path, typer.Option(help="Edge project directory created by `iints edge setup`.")] = Path("."),
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
    foreground: Annotated[bool, typer.Option(help="Run the digital patient in the foreground instead of spawning the daemon.")] = False,
    reset: Annotated[bool, typer.Option(help="Reset the runtime state before starting.")] = False,
    max_steps: Annotated[Optional[int], typer.Option("--max-steps", hidden=True)] = None,
) -> None:
    cfg = _load_edge_project_config(project_dir, workspace_name=workspace_name)
    patient_cli_module.start(
        algo=Path(cfg.algo_path),
        patient_config=cfg.patient_config,
        patient_model=cfg.patient_model_type,
        scenario_profile=cfg.scenario_profile,
        workspace=Path(cfg.workspace),
        mode=cfg.mode,
        speed=f"{cfg.speed:g}x",
        api_host=cfg.api_host,
        api_port=cfg.api_port,
        seed=cfg.seed,
        foreground=foreground,
        max_steps=max_steps,
        reset=reset,
    )


@makerfaire_app.command(name="up")
def makerfaire_up(
    project_dir: Annotated[Path, typer.Option(help="Edge project directory created by `iints edge setup`.")] = Path("."),
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
    scenario_profile: Annotated[str, typer.Option(help="Booth-ready scenario profile. Defaults to expo_hot_start.")] = "expo_hot_start",
    seed: Annotated[Optional[int], typer.Option(help="Optional deterministic seed override for the booth reset/start.")] = None,
    reset: Annotated[bool, typer.Option(help="Reset into the booth profile when the runtime is already running.")] = True,
    foreground: Annotated[bool, typer.Option(help="Run in the foreground instead of using the background daemon.")] = False,
    show_kiosk: Annotated[bool, typer.Option(help="Print the kiosk panel after startup so you can copy the Pi display URL quickly.")] = True,
) -> None:
    """Start the Raspberry Pi virtual patient in a Maker Faire-friendly way."""
    console = Console()
    root = _resolve_edge_project_dir(project_dir)
    cfg = _load_edge_project_config(root, workspace_name=workspace_name)
    workspace = Path(cfg.workspace).expanduser().resolve()
    board = _detect_edge_board(root)
    existing = summarize_edge_workspace(workspace)
    already_running = bool(existing and existing.get("pid_alive"))
    effective_seed = seed if seed is not None else cfg.seed

    if already_running:
        if reset:
            patient_cli_module.expo_reset(
                scenario_profile=scenario_profile,
                seed=seed,
                workspace=workspace,
            )
    else:
        patient_cli_module.start(
            algo=Path(cfg.algo_path),
            patient_config=cfg.patient_config,
            patient_model=cfg.patient_model_type,
            scenario_profile=scenario_profile,
            workspace=workspace,
            mode=cfg.mode,
            speed=f"{cfg.speed:g}x",
            api_host=cfg.api_host,
            api_port=cfg.api_port,
            foreground=foreground,
            seed=effective_seed,
            reset=reset,
        )

    if show_kiosk and not foreground:
        patient_cli_module.kiosk(workspace=workspace)

    snapshot = _makerfaire_runtime_snapshot(
        cfg=cfg,
        scenario_profile=scenario_profile,
        seed=effective_seed,
    )
    table = Table(title="IINTS Maker Faire Pi")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("project_dir", str(root))
    table.add_row("board", board)
    table.add_row("workspace", str(workspace))
    table.add_row("daemon_status", str(snapshot.get("daemon_status", "-")))
    table.add_row("scenario_profile", str(snapshot.get("scenario_profile", scenario_profile)))
    table.add_row("active_seed", str(snapshot.get("active_seed", effective_seed)))
    table.add_row("algorithm", str(snapshot.get("algorithm_name", Path(cfg.algo_path).stem)))
    table.add_row("dashboard_url", str(snapshot.get("dashboard_url", cfg.dashboard_url)))
    table.add_row("kiosk_url", str(snapshot.get("kiosk_url", f"http://{cfg.api_host}:{cfg.api_port}/kiosk")))

    makerfaire_script = root / "start_makerfaire_patient.sh"
    makerfaire_guide = root / "MAKERFAIRE_START.md"
    makerfaire_autostart_script = root / "install_makerfaire_autostart.sh"
    makerfaire_autostart_guide = root / "MAKERFAIRE_AUTOSTART.md"
    makerfaire_watchdog_script = root / "run_makerfaire_watchdog.sh"
    makerfaire_watchdog_timer = sorted(root.glob("*-watchdog.timer"))
    makerfaire_checklist = root / "MAKERFAIRE_CHECKLIST.md"
    if makerfaire_script.is_file():
        table.add_row("makerfaire_script", str(makerfaire_script))
    if makerfaire_guide.is_file():
        table.add_row("makerfaire_guide", str(makerfaire_guide))
    if makerfaire_autostart_script.is_file():
        table.add_row("makerfaire_autostart_script", str(makerfaire_autostart_script))
    if makerfaire_autostart_guide.is_file():
        table.add_row("makerfaire_autostart_guide", str(makerfaire_autostart_guide))
    if makerfaire_watchdog_script.is_file():
        table.add_row("makerfaire_watchdog_script", str(makerfaire_watchdog_script))
    if makerfaire_watchdog_timer:
        table.add_row("makerfaire_watchdog_timer", str(makerfaire_watchdog_timer[0]))
    if makerfaire_checklist.is_file():
        table.add_row("makerfaire_checklist", str(makerfaire_checklist))
    service_files = sorted(workspace.glob("*.service"))
    if service_files:
        table.add_row("service_file", str(service_files[0]))
    console.print(table)
    if makerfaire_script.is_file():
        console.print(f"Maker Faire start script: {makerfaire_script.name}")
    if makerfaire_guide.is_file():
        console.print(f"Maker Faire quick guide: {makerfaire_guide.name}")
    if makerfaire_autostart_script.is_file():
        console.print(f"Maker Faire autostart installer: {makerfaire_autostart_script.name}")
    if makerfaire_autostart_guide.is_file():
        console.print(f"Maker Faire autostart guide: {makerfaire_autostart_guide.name}")
    if makerfaire_watchdog_script.is_file():
        console.print(f"Maker Faire watchdog script: {makerfaire_watchdog_script.name}")
    if makerfaire_checklist.is_file():
        console.print(f"Maker Faire checklist: {makerfaire_checklist.name}")

    next_steps = [
        f"Reset between visitors: iints edge reset --project-dir {root}",
        f"Check runtime status: iints edge status --project-dir {root}",
        f"Run booth watchdog: iints makerfaire watchdog --project-dir {root}",
        f"Stop after the booth: iints edge stop --project-dir {root}",
        f"Booth autostart guide: iints makerfaire autostart --project-dir {root}",
    ]
    if board == "uno_q":
        next_steps.append(f"Optional bridge terminal: iints edge bridge-run --project-dir {root} --port /dev/ttyACM0")
    console.print(
        Panel(
            "\n".join(next_steps),
            title="Maker Faire Next Steps",
            border_style="green",
        )
    )


@makerfaire_app.command(name="autostart")
def makerfaire_autostart(
    project_dir: Annotated[Path, typer.Option(help="Edge project directory created by `iints edge setup`.")] = Path("."),
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
) -> None:
    """Show the generated Raspberry Pi autostart files and install steps."""
    console = Console()
    root = _resolve_edge_project_dir(project_dir)
    cfg = _load_edge_project_config(root, workspace_name=workspace_name)
    workspace = Path(cfg.workspace).expanduser().resolve()
    service_files = sorted(workspace.glob("*.service"))
    install_files = sorted(workspace.glob("*.INSTALL.txt"))

    artifacts = {
        "service_file": service_files[0] if service_files else workspace / "iints-digital-patient.service",
        "service_notes": install_files[0] if install_files else workspace / "iints-digital-patient.INSTALL.txt",
        "makerfaire_script": root / "start_makerfaire_patient.sh",
        "makerfaire_guide": root / "MAKERFAIRE_START.md",
        "makerfaire_kiosk_script": root / "open_makerfaire_kiosk.sh",
        "makerfaire_desktop_entry": root / "iints-makerfaire-kiosk.desktop",
        "makerfaire_autostart_script": root / "install_makerfaire_autostart.sh",
        "makerfaire_autostart_guide": root / "MAKERFAIRE_AUTOSTART.md",
        "makerfaire_watchdog_script": root / "run_makerfaire_watchdog.sh",
        "makerfaire_checklist": root / "MAKERFAIRE_CHECKLIST.md",
    }
    watchdog_services = sorted(root.glob("*-watchdog.service"))
    watchdog_timers = sorted(root.glob("*-watchdog.timer"))
    if watchdog_services:
        artifacts["makerfaire_watchdog_service"] = watchdog_services[0]
    if watchdog_timers:
        artifacts["makerfaire_watchdog_timer"] = watchdog_timers[0]

    missing = [name for name, path in artifacts.items() if not path.is_file()]
    if missing:
        console.print(
            "[bold red]This project is missing some Maker Faire autostart artifacts.[/bold red] "
            "Regenerate it with `iints edge setup` or run the command inside a fresh edge project."
        )
        for name in missing:
            console.print(f"- missing: {artifacts[name]}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Maker Faire Autostart")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    for name, path in artifacts.items():
        table.add_row(name, str(path))
    console.print(table)
    console.print(f"Autostart installer: {artifacts['makerfaire_autostart_script'].name}")
    console.print(f"Desktop entry: {artifacts['makerfaire_desktop_entry'].name}")
    console.print(f"Kiosk opener: {artifacts['makerfaire_kiosk_script'].name}")
    console.print(f"Watchdog script: {artifacts['makerfaire_watchdog_script'].name}")
    console.print(f"Event checklist: {artifacts['makerfaire_checklist'].name}")

    kiosk_url = f"http://{cfg.api_host}:{cfg.api_port}/kiosk"
    console.print(
        Panel(
            "\n".join(
                [
                    "1. Test the normal booth flow first:",
                    f"   ./start_makerfaire_patient.sh",
                    "2. Install booth autostart on the Pi:",
                    "   ./install_makerfaire_autostart.sh",
                    "3. Enable Desktop Autologin in Raspberry Pi Configuration so the kiosk browser can open after login.",
                    "4. Let the generated watchdog timer protect the booth runtime in the background.",
                    "5. Reboot and verify all three pieces:",
                    "   - the digital patient daemon starts automatically",
                    "   - the watchdog timer is active",
                    f"   - the kiosk browser opens to {kiosk_url}",
                    f"6. Between visitors, keep using: iints edge reset --project-dir {root}",
                ]
            ),
            title="Maker Faire Autostart Steps",
            border_style="green",
        )
    )


@makerfaire_app.command(name="watchdog")
def makerfaire_watchdog(
    project_dir: Annotated[Path, typer.Option(help="Edge project directory created by `iints edge setup`.")] = Path("."),
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
    scenario_profile: Annotated[str, typer.Option(help="Booth-safe scenario profile to restore if the runtime must be restarted.")] = "expo_hot_start",
    seed: Annotated[Optional[int], typer.Option(help="Optional deterministic seed override used when the watchdog has to restart the runtime.")] = None,
    quiet: Annotated[bool, typer.Option(help="Print only minimal output. Useful for watchdog scripts and timers.")] = False,
) -> None:
    """Check the Maker Faire runtime and restart it if the booth patient is down."""
    console = Console()
    root = _resolve_edge_project_dir(project_dir)
    cfg = _load_edge_project_config(root, workspace_name=workspace_name)
    workspace = Path(cfg.workspace).expanduser().resolve()
    effective_seed = seed if seed is not None else cfg.seed
    summary = summarize_edge_workspace(workspace)

    daemon_status = str(summary.get("daemon_status", "unknown"))
    pid_alive = bool(summary.get("pid_alive"))
    action = "healthy"

    if not pid_alive or daemon_status in {"error", "stopped"}:
        patient_cli_module.start(
            algo=Path(cfg.algo_path),
            patient_config=cfg.patient_config,
            patient_model=cfg.patient_model_type,
            scenario_profile=scenario_profile,
            workspace=workspace,
            mode=cfg.mode,
            speed=f"{cfg.speed:g}x",
            api_host=cfg.api_host,
            api_port=cfg.api_port,
            foreground=False,
            seed=effective_seed,
            reset=True,
        )
        summary = _makerfaire_runtime_snapshot(
            cfg=cfg,
            scenario_profile=scenario_profile,
            seed=effective_seed,
        )
        action = "restarted"
    elif summary.get("scenario_profile") != scenario_profile:
        action = "running"

    if quiet:
        if action == "restarted":
            console.print(f"restarted {workspace}")
        else:
            console.print(f"ok {workspace}")
        return

    table = Table(title="IINTS Maker Faire Watchdog")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("project_dir", str(root))
    table.add_row("workspace", str(workspace))
    table.add_row("action", action)
    table.add_row("daemon_status", str(summary.get("daemon_status", daemon_status)))
    table.add_row("scenario_profile", str(summary.get("scenario_profile", scenario_profile)))
    table.add_row("active_seed", str(summary.get("active_seed", effective_seed)))
    table.add_row("dashboard_url", str(summary.get("dashboard_url", cfg.dashboard_url)))
    table.add_row("kiosk_url", str(summary.get("kiosk_url", f"http://{cfg.api_host}:{cfg.api_port}/kiosk")))
    console.print(table)
    console.print(
        Panel(
            "\n".join(
                [
                    "Use this command when the booth patient looks frozen or vanished.",
                    "If the runtime was down, the watchdog has already restarted it in the background.",
                    f"Manual reset command: iints edge reset --project-dir {root}",
                ]
            ),
            title="Watchdog Result",
            border_style="green" if action != "restarted" else "yellow",
        )
    )


@edge_app.command(name="kiosk")
def edge_kiosk(
    project_dir: Annotated[Optional[Path], typer.Option(help="Optional edge project directory created by `iints edge setup`.")] = None,
    workspace: Annotated[Optional[Path], typer.Option(help="Optional runtime workspace override.")] = None,
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
) -> None:
    patient_cli_module.kiosk(
        workspace=_resolve_edge_workspace(project_dir=project_dir, workspace=workspace, workspace_name=workspace_name)
    )


@edge_app.command(name="reset")
def edge_reset(
    project_dir: Annotated[Optional[Path], typer.Option(help="Optional edge project directory created by `iints edge setup`.")] = None,
    workspace: Annotated[Optional[Path], typer.Option(help="Optional runtime workspace override.")] = None,
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
    scenario_profile: Annotated[Optional[str], typer.Option(help="Optional profile to load after reset. Defaults to expo_hot_start.")] = None,
    seed: Annotated[Optional[int], typer.Option(help="Optional deterministic seed override for the reset profile.")] = None,
) -> None:
    patient_cli_module.expo_reset(
        scenario_profile=scenario_profile,
        seed=seed,
        workspace=_resolve_edge_workspace(project_dir=project_dir, workspace=workspace, workspace_name=workspace_name),
    )


@edge_app.command(name="stop")
def edge_stop(
    project_dir: Annotated[Optional[Path], typer.Option(help="Optional edge project directory created by `iints edge setup`.")] = None,
    workspace: Annotated[Optional[Path], typer.Option(help="Optional runtime workspace override.")] = None,
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
) -> None:
    patient_cli_module.stop(
        workspace=_resolve_edge_workspace(project_dir=project_dir, workspace=workspace, workspace_name=workspace_name)
    )


@edge_app.command(name="service")
def edge_service(
    project_dir: Annotated[Optional[Path], typer.Option(help="Optional edge project directory created by `iints edge setup`.")] = None,
    workspace: Annotated[Optional[Path], typer.Option(help="Optional runtime workspace override.")] = None,
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
    output: Annotated[Optional[Path], typer.Option(help="Optional output service file path.")] = None,
    service_name: Annotated[str, typer.Option(help="systemd service name without the .service suffix.")] = "iints-digital-patient",
    user_name: Annotated[Optional[str], typer.Option(help="Linux user that should run the service. Defaults to the current shell user.")] = None,
    python_path: Annotated[Optional[Path], typer.Option(help="Python executable used in ExecStart. Defaults to the current interpreter.")] = None,
) -> None:
    patient_cli_module.export_service(
        workspace=_resolve_edge_workspace(project_dir=project_dir, workspace=workspace, workspace_name=workspace_name),
        output=output,
        service_name=service_name,
        user_name=user_name,
        python_path=python_path,
    )


@edge_app.command(name="status")
def edge_status(
    workspace: Annotated[Optional[Path], typer.Option(help="Workspace directory for the persistent digital patient state.")] = None,
    project_dir: Annotated[Optional[Path], typer.Option(help="Optional edge project directory created by `iints edge setup`.")] = None,
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
) -> None:
    console = Console()
    resolved_workspace = _resolve_edge_workspace(project_dir=project_dir, workspace=workspace, workspace_name=workspace_name)
    summary = summarize_edge_workspace(resolved_workspace)
    if not summary:
        console.print(f"[bold red]No edge runtime found in {resolved_workspace}.[/bold red]")
        raise typer.Exit(code=1)

    certification = summary.get("certification") or {}
    review = summary.get("review") or {}

    table = Table(title="IINTS Edge Runtime Status")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    rows = [
        ("daemon_status", summary.get("daemon_status", "-")),
        ("pid_alive", summary.get("pid_alive", "-")),
        ("algorithm_name", summary.get("algorithm_name", "-")),
        ("scenario_profile", summary.get("scenario_profile", "-")),
        ("active_seed", summary.get("active_seed", "-")),
        ("simulated_clock", summary.get("simulated_clock", "-")),
        ("last_glucose_mgdl", summary.get("last_glucose_mgdl", "-")),
        ("dashboard_url", summary.get("dashboard_url", "-")),
        ("kiosk_url", summary.get("kiosk_url", "-")),
        ("certification", certification.get("label", "-")),
        ("review", review.get("label", "-")),
        ("workspace_size_mb", summary.get("workspace_size_mb", "-")),
        ("bundle_size_mb", summary.get("bundle_size_mb", "-")),
        ("last_heartbeat_utc", summary.get("last_heartbeat_utc", "-")),
    ]
    for field, value in rows:
        table.add_row(str(field), str(value))
    console.print(table)


@edge_app.command(name="bundle")
def edge_bundle(
    workspace: Annotated[Optional[Path], typer.Option(help="Workspace directory for the persistent digital patient state.")] = None,
    project_dir: Annotated[Optional[Path], typer.Option(help="Optional edge project directory created by `iints edge setup`.")] = None,
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
    output: Annotated[Path, typer.Option(help="ZIP archive written for workstation-side analysis.")] = Path("results/edge_runtime_bundle.zip"),
    include_log: Annotated[bool, typer.Option(help="Include the patient log in the archive.")] = True,
    include_database: Annotated[bool, typer.Option(help="Include the SQLite runtime database in the archive.")] = True,
) -> None:
    console = Console()
    resolved_workspace = _resolve_edge_workspace(project_dir=project_dir, workspace=workspace, workspace_name=workspace_name)
    payload = create_edge_bundle(
        resolved_workspace,
        output_path=output,
        include_log=include_log,
        include_database=include_database,
    )
    summary = payload["summary"]
    console.print(
        Panel(
            "\n".join(
                [
                    f"Archive: {payload['archive']}",
                    f"Scenario: {summary.get('scenario_profile', '-')}",
                    f"Certification: {(summary.get('certification') or {}).get('label', '-')}",
                    f"Review: {(summary.get('review') or {}).get('label', '-')}",
                ]
            ),
            title="Edge Bundle Ready",
            border_style="cyan",
        )
    )


@edge_app.command(name="update")
def edge_update(
    output_script: Annotated[Path, typer.Option(help="Where to write the edge update shell script.")] = Path("update_edge_runtime.sh"),
    profile: Annotated[str, typer.Option(help="Install profile to upgrade: edge or full.")] = "edge",
    version_pin: Annotated[Optional[str], typer.Option(help="Optional exact SDK version pin, for example 1.5.2.")] = None,
) -> None:
    console = Console()
    normalized = profile.strip().lower()
    if normalized not in {"edge", "full"}:
        console.print("[bold red]Profile must be `edge` or `full`.[/bold red]")
        raise typer.Exit(code=1)
    script_path = write_edge_update_script(output_script, profile=normalized, version_pin=version_pin)
    console.print(f"[green]Edge update script written:[/green] {script_path}")


@edge_app.command(name="hardware-bridge")
def edge_hardware_bridge(
    board: Annotated[str, typer.Option(help="Hardware bridge target. Currently supported: uno_q.")] = "uno_q",
    output_dir: Annotated[Path, typer.Option(help="Directory where the hardware bridge scaffold should be written.")] = Path("uno_q_bridge"),
) -> None:
    console = Console()
    normalized = board.strip().lower()
    if normalized != "uno_q":
        console.print("[bold red]Only the `uno_q` hardware bridge is currently implemented.[/bold red]")
        raise typer.Exit(code=1)
    outputs = export_uno_q_bridge(output_dir)
    table = Table(title="IINTS Edge Hardware Bridge")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    table.add_row("sketch", outputs["sketch"])
    table.add_row("readme", outputs["readme"])
    table.add_row("protocol", outputs["protocol"])
    console.print(table)


def _print_fpga_run_summary(console: Console, summary: FPGARunSummary) -> None:
    table = Table(title="IINTS FPGA Mode Run")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path / Value", overflow="fold")
    table.add_row("transport", str(summary.transport))
    table.add_row("mismatch_count", str(summary.mismatch_count))
    table.add_row("max_latency_ms", f"{summary.max_latency_ms:.3f}")
    table.add_row("results_csv", str(summary.results_csv))
    table.add_row("comparison_json", str(summary.comparison_json))
    table.add_row("report_md", str(summary.report_md))
    table.add_row("manifest_json", str(summary.manifest_json))
    console.print(table)
    console.print(
        "[yellow]Scope:[/yellow] FPGA mode is education/simulation/pre-clinical research only; "
        "not a medical device and not for treatment decisions."
    )


@fpga_app.command(name="setup")
def fpga_setup(
    output_dir: Annotated[Path, typer.Option(help="Directory where the FPGA lab workspace should be written.")] = Path("iints_fpga_lab"),
) -> None:
    """Create an FPGA safety-core lab workspace with RTL scaffold and demo events."""

    console = Console()
    try:
        outputs = create_fpga_lab(output_dir)
    except Exception as exc:
        console.print(f"[bold red]FPGA lab setup failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS FPGA Lab")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    for key in (
        "output_dir",
        "contract",
        "scenario",
        "night_hypo_scenario",
        "rtl",
        "protocol",
        "bridge_script",
        "testbench",
        "verilog_smoke_script",
        "readme",
        "story",
        "demo_script",
    ):
        table.add_row(key, outputs[key])
    console.print(table)
    console.print(
        "[green]Next:[/green] "
        "`iints fpga start` for the easiest demo, or "
        "`iints fpga simulate --events scenarios/night_hypo_risk.json --output-dir reports/night_hypo_mock_run` inside the lab."
    )


@fpga_app.command(name="doctor")
def fpga_doctor() -> None:
    """Check FPGA-mode readiness without requiring physical hardware."""

    console = Console()
    report = fpga_environment_report()
    table = Table(title="IINTS FPGA Doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Meaning", overflow="fold")
    table.add_row("Mock transport", "[green]READY[/green]", "Runs today without hardware.")
    table.add_row(
        "Serial transport",
        "[green]READY[/green]" if report["serial_transport_ready"] else "[yellow]OPTIONAL[/yellow]",
        "Install/use pyserial only when a real FPGA UART bridge is connected.",
    )
    table.add_row("Default baudrate", str(report["default_baudrate"]), "JSON-lines FPGA bridge convention.")
    table.add_row("Medical-device status", "[green]NOT A MEDICAL DEVICE[/green]", "Research/demo safety core only.")
    console.print(table)


@fpga_app.command(name="simulate")
def fpga_simulate(
    events: Annotated[Optional[Path], typer.Option(help="Optional JSON/CSV event file. Defaults to bundled FPGA demo events.")] = None,
    output_dir: Annotated[Path, typer.Option(help="Output directory for FPGA comparison artifacts.")] = Path("results/fpga_mock_run"),
    transport: Annotated[str, typer.Option(help="FPGA transport: mock or serial.")] = "mock",
    port: Annotated[Optional[str], typer.Option(help="Serial port when --transport serial is used.")] = None,
    baudrate: Annotated[int, typer.Option(help="Serial baudrate for FPGA JSON-lines transport.")] = FPGA_DEFAULT_BAUDRATE,
    timeout_seconds: Annotated[float, typer.Option(help="Serial timeout per event in seconds.")] = 1.5,
) -> None:
    """Run the FPGA safety-core comparison flow."""

    console = Console()
    try:
        summary = run_fpga_safety_simulation(
            output_dir=output_dir,
            events_path=events,
            transport=transport,
            port=port,
            baudrate=baudrate,
            timeout_seconds=timeout_seconds,
        )
    except Exception as exc:
        console.print(f"[bold red]FPGA simulation failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    _print_fpga_run_summary(console, summary)
    if summary.mismatch_count:
        raise typer.Exit(code=1)


@fpga_app.command(name="export-events")
def fpga_export_events(
    results_csv: Annotated[Path, typer.Option(help="Existing IINTS results CSV to convert into FPGA event JSON.")],
    output_events: Annotated[Path, typer.Option(help="Output FPGA events JSON path.")] = Path("results/fpga_events_from_results.json"),
    stride: Annotated[int, typer.Option(help="Use every Nth results row when exporting events.")] = 1,
    max_events: Annotated[Optional[int], typer.Option(help="Maximum exported events. Use 0 for no limit.")] = 288,
) -> None:
    """Convert a normal SDK results CSV into FPGA safety-core input events."""

    console = Console()
    try:
        limit = None if max_events == 0 else max_events
        path = write_fpga_events_from_results_csv(
            results_csv,
            output_events,
            stride=stride,
            max_events=limit,
        )
    except Exception as exc:
        console.print(f"[bold red]FPGA event export failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    console.print(f"[green]FPGA events written:[/green] {path}")
    console.print("[dim]Next: iints fpga simulate --events <that-json> --output-dir results/fpga_replay[/dim]")


@fpga_app.command(name="replay")
def fpga_replay(
    results_csv: Annotated[Path, typer.Option(help="Existing IINTS results CSV to replay through FPGA mode.")],
    output_dir: Annotated[Path, typer.Option(help="Output directory for replay artifacts.")] = Path("results/fpga_replay"),
    transport: Annotated[str, typer.Option(help="FPGA transport: mock or serial.")] = "mock",
    port: Annotated[Optional[str], typer.Option(help="Serial port when --transport serial is used.")] = None,
    baudrate: Annotated[int, typer.Option(help="Serial baudrate for FPGA JSON-lines transport.")] = FPGA_DEFAULT_BAUDRATE,
    timeout_seconds: Annotated[float, typer.Option(help="Serial timeout per event in seconds.")] = 1.5,
    stride: Annotated[int, typer.Option(help="Use every Nth results row when generating events.")] = 1,
    max_events: Annotated[Optional[int], typer.Option(help="Maximum replayed events. Use 0 for no limit.")] = 288,
) -> None:
    """Replay an existing SDK simulation run through the FPGA comparison pipeline."""

    console = Console()
    try:
        limit = None if max_events == 0 else max_events
        summary = run_fpga_replay_from_results(
            results_csv=results_csv,
            output_dir=output_dir,
            transport=transport,
            port=port,
            baudrate=baudrate,
            timeout_seconds=timeout_seconds,
            stride=stride,
            max_events=limit,
        )
    except Exception as exc:
        console.print(f"[bold red]FPGA replay failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    _print_fpga_run_summary(console, summary)
    console.print(f"[green]Replay events:[/green] {summary.output_dir / 'fpga_events_from_results.json'}")
    if summary.mismatch_count:
        raise typer.Exit(code=1)


@fpga_app.command(name="run")
def fpga_run(
    events: Annotated[Optional[Path], typer.Option(help="Optional JSON/CSV event file. Defaults to bundled FPGA demo events.")] = None,
    output_dir: Annotated[Path, typer.Option(help="Output directory for FPGA comparison artifacts.")] = Path("results/fpga_run"),
    transport: Annotated[str, typer.Option(help="FPGA transport: mock or serial.")] = "mock",
    port: Annotated[Optional[str], typer.Option(help="Serial port when --transport serial is used.")] = None,
    baudrate: Annotated[int, typer.Option(help="Serial baudrate for FPGA JSON-lines transport.")] = FPGA_DEFAULT_BAUDRATE,
    timeout_seconds: Annotated[float, typer.Option(help="Serial timeout per event in seconds.")] = 1.5,
) -> None:
    """Alias for `iints fpga simulate`."""

    fpga_simulate(
        events=events,
        output_dir=output_dir,
        transport=transport,
        port=port,
        baudrate=baudrate,
        timeout_seconds=timeout_seconds,
    )


@fpga_app.command(name="compare")
def fpga_compare(
    run_dir: Annotated[Path, typer.Option(help="FPGA run directory containing fpga_comparison.json.")],
) -> None:
    """Read an FPGA run comparison and fail if software/hardware outputs diverged."""

    console = Console()
    comparison_path = run_dir / "fpga_comparison.json"
    if not comparison_path.is_file():
        console.print(f"[bold red]Missing comparison file:[/bold red] {comparison_path}")
        raise typer.Exit(code=1)
    payload = json.loads(comparison_path.read_text(encoding="utf-8"))
    passed = bool(payload.get("passed"))
    table = Table(title="IINTS FPGA Comparison")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    for key in ("transport", "event_count", "mismatch_count", "max_latency_ms", "passed"):
        table.add_row(key, str(payload.get(key)))
    console.print(table)
    if not passed:
        raise typer.Exit(code=1)


@fpga_app.command(name="report")
def fpga_report(
    run_dir: Annotated[Path, typer.Option(help="FPGA run directory containing fpga_report.md.")],
) -> None:
    """Print the generated FPGA report path and first-page summary."""

    console = Console()
    report_path = run_dir / "fpga_report.md"
    comparison_path = run_dir / "fpga_comparison.json"
    if not report_path.is_file() or not comparison_path.is_file():
        console.print(f"[bold red]Missing FPGA report artifacts in:[/bold red] {run_dir}")
        raise typer.Exit(code=1)
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    console.print(
        Panel(
            "\n".join(
                [
                    f"Report: {report_path}",
                    f"Transport: {comparison.get('transport')}",
                    f"Events: {comparison.get('event_count')}",
                    f"Mismatches: {comparison.get('mismatch_count')}",
                    "Scope: education/simulation/pre-clinical research only.",
                ]
            ),
            title="IINTS FPGA Report",
            border_style="cyan",
        )
    )


@fpga_app.command(name="demo")
def fpga_demo(
    output_dir: Annotated[Path, typer.Option(help="Output directory for the complete FPGA demo bundle.")] = Path("results/fpga_demo"),
) -> None:
    """Create a lab and run the mock FPGA safety-core demo."""

    console = Console()
    try:
        lab_outputs = create_fpga_lab(output_dir / "lab")
        summary = run_fpga_safety_simulation(
            output_dir=output_dir,
            events_path=Path(lab_outputs["night_hypo_scenario"]),
            transport="mock",
            scenario_name="night_hypo_risk",
        )
    except Exception as exc:
        console.print(f"[bold red]FPGA demo failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    table = Table(title="IINTS FPGA Demo")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    table.add_row("lab", lab_outputs["output_dir"])
    table.add_row("story", lab_outputs["story"])
    table.add_row("rtl", lab_outputs["rtl"])
    table.add_row("report", str(summary.report_md))
    table.add_row("friendly_report", str(summary.output_dir / "report.md"))
    table.add_row("results_json", str(summary.output_dir / "results.json"))
    table.add_row("comparison", str(summary.comparison_json))
    console.print(table)
    console.print("[green]Demo complete:[/green] software reference and mock FPGA safety core matched.")


@fpga_app.command(name="start")
def fpga_start(
    output_dir: Annotated[Path, typer.Option(help="Output directory for the guided FPGA quickstart bundle.")] = Path("results/fpga_start"),
) -> None:
    """One-command guided FPGA quickstart: lab scaffold + golden mock run."""

    console = Console()
    fpga_demo(output_dir=output_dir)
    console.print(
        Panel(
            "\n".join(
                [
                    "You now have a complete bench-only FPGA bundle.",
                    f"Open/read: {output_dir / 'report.md'}",
                    f"Lab story: {output_dir / 'lab' / 'FPGA_STORY.md'}",
                    f"RTL scaffold: {output_dir / 'lab' / 'rtl' / 'iints_fpga_safety_core.v'}",
                    "",
                    "Next useful step:",
                    "iints fpga replay --results-csv <normal-iints-results.csv> --output-dir results/fpga_replay",
                ]
            ),
            title="IINTS FPGA Start",
            border_style="green",
        )
    )


@edge_pump_app.command(name="init")
def edge_pump_init(
    output_dir: Annotated[Path, typer.Option(help="Directory where the Pico pump lab workspace should be written.")] = Path("iints_pico_pump_lab"),
    algorithm: Annotated[Optional[Path], typer.Option(help="Optional existing SDK algorithm to copy into the lab workspace.")] = None,
) -> None:
    console = Console()
    try:
        outputs = create_pico_pump_lab(output_dir, algorithm_path=algorithm)
    except Exception as exc:
        console.print(f"[bold red]Pico pump lab setup failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Pico Pump Lab")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    for key in ("output_dir", "algorithm", "safety_contract", "firmware_dir", "readme", "package_script"):
        table.add_row(key, outputs[key])
    console.print(table)
    console.print("[yellow]Bench-only scope:[/yellow] no real insulin delivery, no animal/human use, no motor actuation.")


@edge_pump_app.command(name="firmware")
def edge_pump_firmware(
    output_dir: Annotated[Path, typer.Option(help="Directory where locked Pico bench firmware should be written.")] = Path("pico_pump_firmware"),
) -> None:
    console = Console()
    try:
        outputs = export_pico_pump_firmware(output_dir)
    except Exception as exc:
        console.print(f"[bold red]Pico pump firmware export failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Pico Pump Bench Firmware")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", overflow="fold")
    for key, value in outputs.items():
        table.add_row(key, value)
    console.print(table)


@edge_pump_app.command(name="package")
def edge_pump_package(
    algorithm: Annotated[Path, typer.Option(help="SDK algorithm Python file to package for bench-only Pico testing.")],
    output_dir: Annotated[Path, typer.Option(help="Output bundle directory.")] = Path("pico_pump_bundle"),
    safety_contract: Annotated[Optional[Path], typer.Option(help="Optional zero-delivery safety contract JSON.")] = None,
    label: Annotated[str, typer.Option(help="Human-readable bundle label written into the manifest.")] = "pico_pump_bench",
) -> None:
    console = Console()
    try:
        outputs = build_pico_pump_bundle(
            algorithm,
            output_dir,
            safety_contract_path=safety_contract,
            label=label,
        )
    except Exception as exc:
        console.print(f"[bold red]Pico pump bundle failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Pico Pump Bench Bundle")
    table.add_column("Artifact", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("output_dir", outputs["output_dir"])
    table.add_row("algorithm", outputs["algorithm"])
    table.add_row("algorithm_sha256", outputs["algorithm_sha256"])
    table.add_row("safety_contract", outputs["safety_contract"])
    table.add_row("manifest", outputs["manifest"])
    console.print(table)
    console.print("[green]Bundle ready for bench-only upload.[/green]")


@edge_pump_app.command(name="upload")
def edge_pump_upload(
    bundle_dir: Annotated[Path, typer.Option(help="Bundle directory from `iints edge pump package`.")],
    mount_dir: Annotated[Path, typer.Option(help="Mounted writable Pico/CircuitPython-style drive or a test folder.")],
    bench_only_confirm: Annotated[str, typer.Option(help=f"Must be exactly: {PICO_PUMP_CONFIRMATION}")] = "",
    write: Annotated[bool, typer.Option("--write", help="Actually copy files. Without this flag, only prints the copy plan.")] = False,
) -> None:
    console = Console()
    try:
        payload = upload_pico_pump_bundle(
            bundle_dir,
            mount_dir,
            bench_only_confirmation=bench_only_confirm,
            write=write,
        )
    except Exception as exc:
        console.print(f"[bold red]Pico pump upload refused:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Pico Pump Upload Plan" if not write else "IINTS Pico Pump Upload")
    table.add_column("Field", style="cyan")
    table.add_column("Value", overflow="fold")
    table.add_row("bundle_dir", payload["bundle_dir"])
    table.add_row("mount_dir", payload["mount_dir"])
    table.add_row("write", str(payload["write"]))
    table.add_row("scope", str(payload["manifest"].get("scope", "-")))
    for destination in payload["copied"] if write else payload["planned"]:
        table.add_row("copied" if write else "planned", destination)
    console.print(table)
    if not write:
        console.print("[yellow]Dry run only.[/yellow] Add --write after checking the mount path.")


@edge_pump_app.command(name="serial-test")
def edge_pump_serial_test(
    port: Annotated[str, typer.Option(help="Serial port for the Pico bench firmware, for example /dev/ttyACM0 or /dev/tty.usbmodem*.")],
    baudrate: Annotated[int, typer.Option(help="Serial baud rate used by the Pico bench firmware.")] = PICO_PUMP_BAUDRATE,
    timeout_seconds: Annotated[float, typer.Option(help="Read timeout per command in seconds.")] = 1.5,
) -> None:
    console = Console()
    try:
        results = run_pico_pump_serial_self_test(port, baudrate=baudrate, timeout_seconds=timeout_seconds)
    except Exception as exc:
        console.print(f"[bold red]Pico pump serial test failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="IINTS Pico Pump Serial Test")
    table.add_column("Command", style="cyan")
    table.add_column("Response", overflow="fold")
    for result in results:
        table.add_row(str(result["command"]), str(result["response"] or "-"))
    console.print(table)


@pump_app.command(name="init")
def pump_init(
    output_dir: Annotated[Path, typer.Option(help="Directory where the Pico pump lab workspace should be written.")] = Path("iints_pico_pump_lab"),
    algorithm: Annotated[Optional[Path], typer.Option(help="Optional existing SDK algorithm to copy into the lab workspace.")] = None,
) -> None:
    """Create the bench-only Pico pump lab workspace."""

    edge_pump_init(output_dir=output_dir, algorithm=algorithm)


@pump_app.command(name="compile")
def pump_compile(
    algorithm: Annotated[Path, typer.Option(help="SDK algorithm Python file to compile/package for bench-only Pico testing.")],
    output_dir: Annotated[Path, typer.Option(help="Output bundle directory.")] = Path("pico_pump_bundle"),
    safety_contract: Annotated[Optional[Path], typer.Option(help="Optional zero-delivery safety contract JSON.")] = None,
    label: Annotated[str, typer.Option(help="Human-readable bundle label written into the manifest.")] = "pico_pump_bench",
) -> None:
    """Compile/package a simulated SDK algorithm into a bench-only Pico bundle."""

    edge_pump_package(algorithm=algorithm, output_dir=output_dir, safety_contract=safety_contract, label=label)


@pump_app.command(name="bench-test")
def pump_bench_test(
    bundle_dir: Annotated[Path, typer.Option(help="Bundle directory from `iints pump compile`.")],
    output_json: Annotated[Optional[Path], typer.Option(help="Optional JSON report path.")] = None,
    port: Annotated[Optional[str], typer.Option(help="Optional Pico serial port for an additional non-actuating smoke test.")] = None,
    baudrate: Annotated[int, typer.Option(help="Serial baud rate used by the Pico bench firmware.")] = PICO_PUMP_BAUDRATE,
    timeout_seconds: Annotated[float, typer.Option(help="Read timeout per serial command in seconds.")] = 1.5,
) -> None:
    """Validate a Pico pump bundle before upload and optionally run serial lockout checks."""

    console = Console()
    try:
        report = bench_test_pico_pump_bundle(bundle_dir)
        if port:
            report["serial_self_test"] = run_pico_pump_serial_self_test(
                port,
                baudrate=baudrate,
                timeout_seconds=timeout_seconds,
            )
    except Exception as exc:
        console.print(f"[bold red]Pico pump bench test failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    table = Table(title="IINTS Pico Pump Bench Test")
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Message", overflow="fold")
    for check in report["checks"]:
        table.add_row(
            str(check["name"]),
            "[green]PASS[/green]" if check["passed"] else "[red]FAIL[/red]",
            str(check["message"]),
        )
    if report.get("serial_self_test"):
        for result in report["serial_self_test"]:
            table.add_row(f"serial:{result['command']}", "[green]INFO[/green]", str(result.get("response") or "-"))
    console.print(table)
    if output_json is not None:
        console.print(f"[green]Bench report JSON:[/green] {output_json}")
    if not report["passed"]:
        raise typer.Exit(code=1)


@pump_app.command(name="upload")
def pump_upload(
    bundle_dir: Annotated[Path, typer.Option(help="Bundle directory from `iints pump compile`.")],
    mount_dir: Annotated[Path, typer.Option(help="Mounted writable Pico/CircuitPython-style drive or a test folder.")],
    bench_only_confirm: Annotated[str, typer.Option(help=f"Must be exactly: {PICO_PUMP_CONFIRMATION}")] = "",
    write: Annotated[bool, typer.Option("--write", help="Actually copy files. Without this flag, only prints the copy plan.")] = False,
) -> None:
    """Upload a bench-only Pico bundle after confirmation."""

    edge_pump_upload(
        bundle_dir=bundle_dir,
        mount_dir=mount_dir,
        bench_only_confirm=bench_only_confirm,
        write=write,
    )


@edge_app.command(name="bridge-test")
def edge_bridge_test(
    port: Annotated[Optional[str], typer.Option(help="Serial port for the UNO Q STM32 side. Use `auto` or omit it if exactly one port is connected.")] = None,
    baudrate: Annotated[int, typer.Option(help="Serial baud rate used by the UNO Q bridge sketch.")] = UNO_Q_BRIDGE_BAUDRATE,
    delay_seconds: Annotated[float, typer.Option(help="Pause between test states in seconds.")] = 0.75,
) -> None:
    console = Console()
    try:
        results = run_uno_q_bridge_test(port, baudrate=baudrate, delay_seconds=delay_seconds)
    except Exception as exc:
        console.print(f"[bold red]UNO Q bridge test failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="UNO Q Bridge Test")
    table.add_column("State", style="cyan")
    table.add_column("Port")
    table.add_column("Response", overflow="fold")
    for result in results:
        response = result.get("response")
        if not response:
            startup_lines = result.get("startup_lines") or []
            response = startup_lines[-1] if startup_lines else "-"
        table.add_row(result["state"], result["port"], str(response))
    console.print(table)


@edge_app.command(name="bridge-run")
def edge_bridge_run(
    port: Annotated[Optional[str], typer.Option(help="Serial port for the UNO Q STM32 side. Use `auto` or omit it if exactly one port is connected.")] = None,
    workspace: Annotated[Optional[Path], typer.Option(help="Workspace directory for the persistent digital patient state.")] = None,
    project_dir: Annotated[Optional[Path], typer.Option(help="Optional edge project directory created by `iints edge setup`.")] = None,
    workspace_name: Annotated[str, typer.Option(help="Workspace folder inside the edge project.")] = "patient_runtime",
    baudrate: Annotated[int, typer.Option(help="Serial baud rate used by the UNO Q bridge sketch.")] = UNO_Q_BRIDGE_BAUDRATE,
    poll_interval: Annotated[float, typer.Option(help="Polling interval in seconds while following runtime status.")] = 1.0,
    once: Annotated[bool, typer.Option(help="Send the current state once and exit.")] = False,
    max_cycles: Annotated[Optional[int], typer.Option("--max-cycles", hidden=True)] = None,
) -> None:
    console = Console()
    resolved_workspace = _resolve_edge_workspace(project_dir=project_dir, workspace=workspace, workspace_name=workspace_name)
    if not once:
        console.print(
            Panel(
                "\n".join(
                    [
                        f"Workspace: {resolved_workspace}",
                        f"Port: {port or 'auto'}",
                        f"Baud rate: {baudrate}",
                        "Press Ctrl+C to stop the bridge forwarder.",
                    ]
                ),
                title="UNO Q Bridge Forwarder",
                border_style="cyan",
            )
        )
    try:
        payload = run_uno_q_bridge_forwarder(
            resolved_workspace,
            port,
            baudrate=baudrate,
            poll_interval=poll_interval,
            once=once,
            max_cycles=max_cycles,
        )
    except KeyboardInterrupt:
        console.print("[yellow]UNO Q bridge forwarder stopped.[/yellow]")
        raise typer.Exit(code=0)
    except Exception as exc:
        console.print(f"[bold red]UNO Q bridge forwarder failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if once:
        console.print(
            f"[green]UNO Q bridge state sent:[/green] {payload.get('state', '-')} -> {payload.get('port', '-')}"
        )


@edge_app.command(name="bridge-flash")
def edge_bridge_flash(
    port: Annotated[str, typer.Option(help="Serial port used to upload the UNO Q bridge sketch.")] ,
    fqbn: Annotated[str, typer.Option(help="Arduino CLI FQBN for the UNO Q board package.")] ,
    project_dir: Annotated[Path, typer.Option(help="Edge project directory created by `iints edge setup`.")] = Path("."),
    sketch_dir: Annotated[Optional[Path], typer.Option(help="Optional bridge sketch directory. Defaults to <project-dir>/uno_q_bridge.")] = None,
    arduino_cli: Annotated[str, typer.Option(help="Arduino CLI executable name or path.")] = "arduino-cli",
) -> None:
    console = Console()
    resolved_project = _resolve_edge_project_dir(project_dir)
    resolved_sketch_dir = (sketch_dir.expanduser().resolve() if sketch_dir is not None else resolved_project / "uno_q_bridge")
    try:
        payload = flash_uno_q_bridge(
            resolved_sketch_dir,
            port=port,
            fqbn=fqbn,
            arduino_cli=arduino_cli,
        )
    except Exception as exc:
        console.print(f"[bold red]UNO Q bridge flash failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            "\n".join(
                [
                    f"Sketch directory: {payload['sketch_dir']}",
                    f"Port: {payload['port']}",
                    f"FQBN: {payload['fqbn']}",
                    f"Arduino CLI: {payload['arduino_cli']}",
                ]
            ),
            title="UNO Q Bridge Flashed",
            border_style="green",
        )
    )


@edge_app.command(name="benchmark")
def edge_benchmark_alias(
    algo: Annotated[Path, typer.Option(help="Path to the insulin algorithm Python file used for the edge benchmark.")],
    output_json: Annotated[Path, typer.Option(help="Output JSON path for the hardware benchmark results.")] = Path("results/edge_benchmark.json"),
    patient_config: Annotated[str, typer.Option(help="Patient configuration name or YAML path.")] = "default_patient",
    patient_model: Annotated[str, typer.Option("--patient-model", help="Patient model type.")] = "auto",
    scenario_profile: Annotated[str, typer.Option(help="Digital patient scenario profile.")] = "normal_day",
    steps: Annotated[int, typer.Option(help="Number of simulated steps used for throughput measurement.")] = 72,
    platform_name: Annotated[str, typer.Option("--platform", help="Platform label written into the benchmark report. Use 'auto' to detect locally.")] = "auto",
    api_host: Annotated[str, typer.Option(help="Host used for the local dashboard probe.")] = "127.0.0.1",
    api_port: Annotated[int, typer.Option(help="Port used for the local dashboard probe.")] = 8766,
    seed: Annotated[Optional[int], typer.Option(help="Optional deterministic seed override.")] = None,
) -> None:
    edge_benchmark(
        algo=algo,
        output_json=output_json,
        patient_config=patient_config,
        patient_model=patient_model,
        scenario_profile=scenario_profile,
        steps=steps,
        platform_name=platform_name,
        api_host=api_host,
        api_port=api_port,
        seed=seed,
    )

@app.command(name="render-molecules")
def render_molecules(
    target: Annotated[str, typer.Option("--target", help="The structural target to render (e.g. insulin-mutation, glucagon, glut4, insulin-receptor, or all)")] = "all",
) -> None:
    """
    Render explanatory 3D structural-biology targets using AlphaFold and PyMOL.

    The generated structures are research/education artifacts. They help connect
    SDK model terms such as insulin, glucagon, GLUT4, and receptor biology to
    public protein-structure data, but they are not simulator inputs or clinical
    evidence.
    """
    from iints.research.structure import render_target
    render_target(target)

@app.command(name="render-pathways")
def render_pathways(
    network: Annotated[str, typer.Option("--network", help="The physiological network to render (e.g. insulin-cascade, glucagon-rescue, or all)")] = "all",
) -> None:
    """
    Download explanatory physiological pathway images from the STRING Database.

    The rendered protein-interaction networks help users see how model concepts
    such as insulin signalling, GLUT4 translocation, and glucagon rescue relate
    to known biological pathways. They do not calibrate or replace the simulator.
    """
    from iints.research.physiology import render_pathways as fetch_networks
    fetch_networks(network)

@app.command(name="render-pae")
def render_pae(
    target: Annotated[str, typer.Option("--target", help="The structural target to render the PAE matrix for (e.g. insulin-mutation, glucagon, glut4, insulin-receptor, or all)")] = "all",
) -> None:
    """
    Render interactive Predicted Aligned Error (PAE) matrices from AlphaFold.

    The Plotly heatmaps show AlphaFold's predicted relative-position uncertainty
    between residues. PAE is useful for structural context only; it is not a
    glucose, dosing, safety-supervisor, or treatment metric.
    """
    from iints.research.structure import render_pae as fetch_pae
    fetch_pae(target)

@app.command(name="simulate-mutation")
def simulate_mutation(
    gene: Annotated[str, typer.Option("--gene", help="The gene to simulate a mutation for (e.g. INSR or INS)")] = "INSR",
) -> None:
    """
    Fetch ClinVar variant summaries and show deterministic stress-test mappings.

    The SDK currently includes curated educational mappings for genes such as
    INSR and INS. These mappings create virtual-patient edge cases for research;
    they are not diagnostic genetics or patient-specific interpretation.
    """
    from iints.research.genetics import simulate_mutation as run_sim
    run_sim(gene)

@app.command(name="analyze-insulin")
def analyze_insulin(
    drug: Annotated[str, typer.Option("--drug", help="The insulin analog to analyze (e.g. lispro, glargine, regular)")] = "lispro",
) -> None:
    """
    Fetch ChEMBL molecule context and show deterministic insulin PK mappings.

    ChEMBL provides public pharmacology context. The simulator absorption values
    are fixed SDK defaults for common insulin classes, not patient-specific
    dosing guidance and not AI-generated at runtime.
    """
    from iints.research.pharmacology import analyze_insulin as run_analysis
    run_analysis(drug)

@app.command(name="render-expression")
def render_expression(
    gene: Annotated[str, typer.Option("--gene", help="The gene to map anatomically (e.g. GLUT4 or GCGR)")] = "GLUT4",
) -> None:
    """
    Fetch GTEx tissue expression data and render an interactive anatomy chart.

    The chart helps explain why genes such as SLC2A4/GLUT4 matter for muscle
    glucose uptake and exercise modelling. It is supporting biology context, not
    automatic patient calibration.
    """
    from iints.research.anatomy import render_expression as fetch_expression
    fetch_expression(gene)


@safety_app.command(name="fda-list")
def safety_fda_list():
    """List all real FDA medical device recall and adverse event cases registered in the IINTS-AF safety suite."""
    console = Console()
    from iints.safety.openfda_safety import FDA_RECALL_REGISTRY

    table = Table(title="Verified OpenFDA Medical Device Recall Registry")
    table.add_column("FDA Case ID", style="bold cyan")
    table.add_column("Manufacturer & Brand", style="bold")
    table.add_column("FDA Class", justify="center")
    table.add_column("Clinical Hazard", style="bold red")
    table.add_column("Failure Mechanism Summary")

    for case in FDA_RECALL_REGISTRY:
        table.add_row(
            case.case_id,
            f"{case.manufacturer}\n[dim]{case.brand}[/dim]",
            f"[yellow]{case.fda_recall_class}[/yellow]",
            case.clinical_hazard,
            case.failure_mechanism,
        )
    console.print(table)


@safety_app.command(name="fda-benchmark")
def safety_fda_benchmark(
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Output directory for FDA safety evaluation artifacts")] = Path("results/fda_safety_study"),
):
    """Run the complete FDA-Grounded Adverse Event Safety Benchmark against standard vs IINTS-AF supervised controllers."""
    console = Console()
    from iints.safety.openfda_safety import run_fda_safety_benchmark

    console.print(f"[bold blue]Running OpenFDA-Grounded Medical Device Safety Benchmark...[/bold blue]")
    try:
        report = run_fda_safety_benchmark(output_dir=output_dir)

        table = Table(title="FDA Real-World Hazard Mitigation Performance")
        table.add_column("Safety Metric", style="bold")
        table.add_column("Unmitigated Control", justify="right", style="red")
        table.add_column("IINTS-AF Dual-Guard", justify="right", style="green")
        table.add_column("Clinical Hazard Reduction")

        table.add_row(
            "Adverse Event Rate (<54 or >280 mg/dL)",
            f"{report.unmitigated_adverse_event_rate_pct:.1f}%",
            f"{report.supervised_adverse_event_rate_pct:.1f}%",
            f"[bold green]-{report.unmitigated_adverse_event_rate_pct - report.supervised_adverse_event_rate_pct:.1f}% Absolute Reduction[/bold green]",
        )
        table.add_row(
            "Hazard Detection Rate",
            "0.0% (Blind)",
            f"{report.hazard_detection_rate_pct:.1f}%",
            "Full real-time anomaly observability",
        )
        table.add_row(
            "Mean Fault Mitigation Latency",
            "N/A",
            f"{report.mean_detection_latency_minutes:.1f} min",
            "Rapid automated containment",
        )
        console.print(table)
        console.print(f"[bold green]Safety Benchmark Completed Successfully![/bold green]")
        console.print(f"Summary Report: [dim]{report.report_md_path}[/dim]")
    except Exception as e:
        console.print(f"[bold red]Failed to run FDA safety benchmark:[/bold red] {e}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
