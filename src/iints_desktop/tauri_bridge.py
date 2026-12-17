from __future__ import annotations

import argparse
import base64
import contextlib
import importlib.util
import io
import json
import math
import os
import shutil
import sys
import time
import traceback
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from iints_desktop.engine import (
    get_desktop_environment,
    list_desktop_presets,
    read_run_history,
    run_demo_preset,
)
from iints_desktop.evidence_connectors import list_evidence_connectors
from iints_desktop.local_ai import (
    ask_local_ai,
    check_local_ai,
    list_local_ai_models,
    resolve_ollama_executable,
    start_local_ai_stack,
)
from iints_desktop.results import load_compartment_timeline, load_results_preview
from iints_desktop.update import get_desktop_update_info


DESKTOP_BRIDGE_API_VERSION = 4


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return str(value)


def _emit(payload: dict[str, Any]) -> int:
    sys.stdout.write(json.dumps(_json_safe(payload), ensure_ascii=False) + "\n")
    return 0


def _ok(data: dict[str, Any]) -> int:
    return _emit({"ok": True, "data": data})


def _fail(message: str, *, details: str | None = None) -> int:
    return _emit({"ok": False, "error": message, "details": details})


def _write_progress(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(_json_safe(payload))
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(raw, encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            # Windows NTFS raises WinError 5 if the Tauri UI reader holds a transient read handle
            time.sleep(0.008 * (attempt + 1))
    try:
        path.write_text(raw, encoding="utf-8")
    except OSError:
        pass
    try:
        temporary.unlink(missing_ok=True)
    except OSError:
        pass


def _status(_args: argparse.Namespace) -> int:
    env = get_desktop_environment(qt_available=False)
    return _ok(
        {
            "sdk_version": env.sdk_version,
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "bridge": "iints_desktop.tauri_bridge",
            "bridge_api_version": DESKTOP_BRIDGE_API_VERSION,
            "features": ["automatic_run_bundle", "remote_compute"],
            "research_only": True,
            "medical_device": False,
        }
    )


def _workflows(_args: argparse.Namespace) -> int:
    workflows = [
        {
            "key": preset.key,
            "title": preset.title,
            "preset_name": preset.preset_name,
            "audience": preset.audience,
            "description": preset.description,
            "expected_output": preset.expected_output,
            "talk_track": list(preset.talk_track),
        }
        for preset in list_desktop_presets()
    ]
    return _ok({"workflows": workflows})


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def _diagnostics(_args: argparse.Namespace) -> int:
    env = get_desktop_environment(qt_available=_module_available("PySide6"))
    optional_modules = {
        "pandas": _module_available("pandas"),
        "matplotlib": _module_available("matplotlib"),
        "plotly": _module_available("plotly"),
        "torch": _module_available("torch"),
        "onnx": _module_available("onnx"),
        "onnxruntime": _module_available("onnxruntime"),
        "roadrunner": _module_available("roadrunner"),
        "fmpy": _module_available("fmpy"),
        "mdmp_core.crypto": _module_available("mdmp_core.crypto"),
        "PySide6": _module_available("PySide6"),
    }
    recommended_checks = []
    if not optional_modules["pandas"]:
        recommended_checks.append("Install the SDK with the tauri-engine extra so CSV previews can load.")
    if not optional_modules["matplotlib"]:
        recommended_checks.append("Install matplotlib for generated preview graphs.")
    if not optional_modules["mdmp_core.crypto"]:
        recommended_checks.append("Install the mdmp extra before creating signed MDMP certificates.")
    if not optional_modules["roadrunner"]:
        recommended_checks.append(
            "Install the tauri-engine or mechanistic extra to execute SBML models; safe structural inspection remains available."
        )
    if not optional_modules["fmpy"]:
        recommended_checks.append(
            "Install the tauri-engine or fmi extra only when trusted FMU execution is needed; static inspection remains available."
        )
    ollama_on_path = shutil.which("ollama")
    ollama_executable = resolve_ollama_executable()
    if ollama_executable is None:
        recommended_checks.append("Install Ollama if you want local AI analysis.")

    return _ok(
        {
            "sdk_version": env.sdk_version,
            "bridge_api_version": DESKTOP_BRIDGE_API_VERSION,
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "cwd": Path.cwd(),
            "iints_python_env": os.getenv("IINTS_PYTHON"),
            "research_only": True,
            "medical_device": False,
            "optional_modules": optional_modules,
            "ollama_installed": ollama_executable is not None,
            "ollama_on_path": ollama_on_path is not None,
            "ollama_path": ollama_executable,
            "recommended_checks": recommended_checks,
        }
    )


def _update_info(args: argparse.Namespace) -> int:
    return _ok(
        asdict(
            get_desktop_update_info(
                app_version=args.app_version,
                refresh=bool(args.refresh),
                offline=bool(args.offline),
            )
        )
    )


def _image_data_url(path: Path) -> str | None:
    try:
        payload = base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        return None
    return f"data:image/png;base64,{payload}"


def _molecules(args: argparse.Namespace) -> int:
    from iints_desktop.molecules import (
        MoleculeStructureError,
        list_molecule_assets,
        load_molecule_backbone,
        pae_html_path,
    )

    structural_output = (
        Path(args.output_dir).expanduser().resolve() / "structural"
        if args.output_dir
        else Path("results") / "structural"
    )
    molecules = []
    for molecule in list_molecule_assets():
        pae_path = (
            pae_html_path(molecule.pae_target, structural_output)
            if molecule.pae_target
            else None
        )
        backbone_payload: dict[str, Any] | None = None
        structure_error: str | None = None
        try:
            backbone = load_molecule_backbone(molecule.structure_path)
            backbone_payload = {
                "center": backbone.center,
                "radius": backbone.radius,
                "chain_count": backbone.chain_count,
                "atoms": [
                    {
                        "chain_id": atom.chain_id,
                        "residue_index": atom.residue_index,
                        "residue_name": atom.residue_name,
                        "x": atom.x,
                        "y": atom.y,
                        "z": atom.z,
                        "confidence": atom.confidence,
                    }
                    for atom in backbone.atoms
                ],
            }
        except MoleculeStructureError as exc:
            structure_error = str(exc)
        molecules.append(
            {
                "key": molecule.key,
                "title": molecule.title,
                "uniprot_id": molecule.uniprot_id,
                "image_path": molecule.image_path,
                "image_data_url": _image_data_url(molecule.image_path),
                "structure_path": molecule.structure_path,
                "explanation": molecule.explanation,
                "sdk_link": molecule.sdk_link,
                "pae_target": molecule.pae_target,
                "pae_note": molecule.pae_note,
                "pae_path": pae_path,
                "pae_exists": bool(pae_path and pae_path.exists()),
                "image_exists": molecule.image_path.is_file(),
                "structure_exists": molecule.structure_path.is_file(),
                "structure_error": structure_error,
                "backbone": backbone_payload,
                "alphafold_url": f"https://alphafold.ebi.ac.uk/entry/{molecule.uniprot_id}",
            }
        )
    return _ok({"molecules": molecules})


def _molecule_pae(args: argparse.Namespace) -> int:
    from iints.research.structure import render_pae

    output_dir = Path(args.output_dir).expanduser().resolve() / "structural"
    # render_pae uses Rich for CLI progress. The desktop bridge must keep
    # stdout as one machine-readable JSON object.
    with contextlib.redirect_stdout(io.StringIO()):
        results = render_pae(args.target, output_dir=output_dir)
    if len(results) != 1:
        raise RuntimeError(f"Expected one PAE artifact for {args.target}, received {len(results)}.")
    result = results[0]
    return _ok(
        {
            **asdict(result),
            "output_dir": output_dir,
            "research_only": True,
            "medical_device": False,
        }
    )


def _evidence_connectors(_args: argparse.Namespace) -> int:
    connectors = [asdict(connector) for connector in list_evidence_connectors()]
    return _ok(
        {
            "connectors": connectors,
            "research_only": True,
            "medical_device": False,
        }
    )


def _genomics_sim(args: argparse.Namespace) -> int:
    from iints.research.genomics_engine import GenomicsEngine

    html_path, metadata = GenomicsEngine.run_multi_scale_simulation(
        gene=args.gene,
        variant=args.variant,
        out_dir=Path(args.output_dir).expanduser().resolve() / "structural",
        duration_minutes=max(60, min(int(args.duration_minutes), 24 * 60)),
    )
    return _ok(
        {
            "html_path": html_path,
            "output_dir": html_path.parent,
            "metadata": metadata,
            "research_only": True,
            "medical_device": False,
        }
    )


def _tissue_stress(args: argparse.Namespace) -> int:
    from iints.research.tissue_stressor import TissueStressor

    muscle_scalar = max(0.0, min(float(args.muscle_percent), 100.0)) / 100.0
    liver_scalar = max(0.0, min(float(args.liver_percent), 100.0)) / 100.0
    # TissueStressor uses Rich for CLI feedback. The Tauri bridge must emit
    # exactly one JSON object on stdout, so capture incidental console text.
    with contextlib.redirect_stdout(io.StringIO()):
        html_path, metadata = TissueStressor.run_stress_test(
            muscle_scalar=muscle_scalar,
            liver_scalar=liver_scalar,
            output_dir=Path(args.output_dir).expanduser().resolve() / "structural",
        )
    return _ok(
        {
            "html_path": html_path,
            "output_dir": html_path.parent,
            "metadata": metadata,
            "research_only": True,
            "medical_device": False,
        }
    )


def _mechanistic_status(_args: argparse.Namespace) -> int:
    from iints.research.mechanistic_models import roadrunner_status

    return _ok({**roadrunner_status(), "inspection_available": True, "research_only": True})


def _mechanistic_inspect(args: argparse.Namespace) -> int:
    from iints.research.mechanistic_models import inspect_sbml_model, sbml_summary_payload

    summary = inspect_sbml_model(Path(args.model))
    return _ok(
        {
            "summary": sbml_summary_payload(summary),
            "research_only": True,
            "medical_device": False,
            "schema_validation_performed": False,
        }
    )


def _mechanistic_run(args: argparse.Namespace) -> int:
    from iints.research.mechanistic_models import run_sbml_model

    result = run_sbml_model(
        Path(args.model),
        Path(args.output_dir),
        start=float(args.start),
        end=float(args.end),
        points=int(args.points),
        variables=args.variable or (),
        source_url=args.source_url,
        model_license=args.model_license,
    )
    return _ok(
        {
            **asdict(result),
            "research_only": True,
            "medical_device": False,
        }
    )


def _cross_scale_status(_args: argparse.Namespace) -> int:
    from iints.research.alphagenome_engine import alphagenome_status
    from iints.research.cellml_models import opencor_status
    from iints.research.copasi_models import copasi_status
    from iints.research.fmi_models import fmpy_status

    return _ok(
        {
            "copasi": copasi_status(),
            "opencor": opencor_status(),
            "fmpy": fmpy_status(),
            "alphagenome": alphagenome_status(),
            "static_inspection": {"copasi": True, "cellml": True, "fmu": True},
            "bindingdb": {"available": True, "network_required": True, "verified_tls": True},
            "research_only": True,
            "medical_device": False,
        }
    )


def _copasi_inspect(args: argparse.Namespace) -> int:
    from iints.research.copasi_models import copasi_summary_payload, inspect_copasi_model

    summary = inspect_copasi_model(Path(args.model))
    return _ok({"summary": copasi_summary_payload(summary), "research_only": True, "medical_device": False})


def _copasi_run(args: argparse.Namespace) -> int:
    from iints.research.copasi_models import run_copasi_model

    result = run_copasi_model(
        Path(args.model),
        Path(args.output_dir),
        scheduled_task=args.task,
        timeout_seconds=int(args.timeout_seconds),
        allow_external_execution=bool(args.allow_external_execution),
    )
    return _ok({**asdict(result), "research_only": True, "medical_device": False})


def _cellml_inspect(args: argparse.Namespace) -> int:
    from iints.research.cellml_models import cellml_summary_payload, inspect_cellml_model

    summary = inspect_cellml_model(Path(args.model))
    return _ok({"summary": cellml_summary_payload(summary), "research_only": True, "medical_device": False})


def _cellml_validate(args: argparse.Namespace) -> int:
    from iints.research.cellml_models import validate_cellml_model

    result = validate_cellml_model(
        Path(args.model),
        Path(args.output_dir),
        timeout_seconds=int(args.timeout_seconds),
    )
    return _ok({**asdict(result), "research_only": True, "medical_device": False})


def _fmi_inspect(args: argparse.Namespace) -> int:
    from iints.research.fmi_models import fmu_summary_payload, inspect_fmu_model

    summary = inspect_fmu_model(Path(args.model))
    return _ok({"summary": fmu_summary_payload(summary), "research_only": True, "medical_device": False})


def _fmi_run(args: argparse.Namespace) -> int:
    from iints.research.fmi_models import run_fmu_model

    result = run_fmu_model(
        Path(args.model),
        Path(args.output_dir),
        start=float(args.start),
        end=float(args.end),
        output_interval=float(args.output_interval),
        variables=args.variable or (),
        timeout_seconds=int(args.timeout_seconds),
        allow_native_execution=bool(args.trust_native_code),
    )
    return _ok({**asdict(result), "research_only": True, "medical_device": False})


def _binding_query(args: argparse.Namespace) -> int:
    from iints.research.binding_evidence import query_bindingdb_uniprot

    result = query_bindingdb_uniprot(
        args.uniprot,
        Path(args.output_dir),
        cutoff_nm=int(args.cutoff_nm),
        max_records=int(args.max_records),
        timeout_seconds=int(args.timeout_seconds),
    )
    return _ok({**asdict(result), "research_only": True, "medical_device": False})


def _alphagenome_status(_args: argparse.Namespace) -> int:
    from iints.research.alphagenome_engine import alphagenome_status

    return _ok(alphagenome_status())


def _alphagenome_genes(_args: argparse.Namespace) -> int:
    from iints.research.alphagenome_engine import list_diabetes_alphagenome_loci

    return _ok(
        {
            "genes": list_diabetes_alphagenome_loci(),
            "research_only": True,
            "medical_device": False,
        }
    )


def _alphagenome_query(args: argparse.Namespace) -> int:
    from iints.research.alphagenome_engine import query_alphagenome_variants

    modalities = [item.strip() for item in str(args.modalities).split(",") if item.strip()]
    tfs = [item.strip() for item in str(args.tf or "").split(",") if item.strip()]
    result = query_alphagenome_variants(
        args.variant,
        Path(args.output_dir),
        biosample=args.biosample,
        modalities=modalities or ("RNA_SEQ", "DNASE", "CHIP_TF"),
        tfs=tfs,
        offline=bool(args.offline),
    )
    return _ok({**asdict(result), "research_only": True, "medical_device": False})


def _alphagenome_region(args: argparse.Namespace) -> int:
    from iints.research.alphagenome_engine import scan_alphagenome_region

    modalities = [item.strip() for item in str(args.modalities).split(",") if item.strip()]
    tfs = [item.strip() for item in str(args.tf or "").split(",") if item.strip()]
    result = scan_alphagenome_region(
        args.region,
        Path(args.output_dir),
        biosample=args.biosample,
        modalities=modalities or ("RNA_SEQ", "DNASE", "CHIP_TF"),
        tfs=tfs,
        min_phred=float(args.min_phred),
        top_k=int(args.top_k),
        offline=bool(args.offline),
    )
    return _ok({**asdict(result), "research_only": True, "medical_device": False})


def _run(args: argparse.Namespace) -> int:
    progress_path = Path(args.progress_file).expanduser().resolve() if args.progress_file else None
    cancel_path = Path(args.cancel_file).expanduser().resolve() if args.cancel_file else None
    _write_progress(
        progress_path,
        {
            "phase": "preparing",
            "progress_percent": 0.0,
            "message": "Preparing deterministic SDK workflow",
        },
    )

    last_written_pct = -999.0
    last_written_ts = 0.0

    def step_callback(step: int, duration: int, glucose_mgdl: float) -> None:
        nonlocal last_written_pct, last_written_ts
        if cancel_path is not None and cancel_path.exists():
            raise RuntimeError("Workflow cancelled by the desktop user.")
        duration_value = max(1, int(duration))
        progress = min(80.0, max(0.0, float(step) / float(duration_value) * 80.0))
        now_ts = time.monotonic()
        if (
            int(step) < duration_value
            and (progress - last_written_pct) < 2.0
            and (now_ts - last_written_ts) < 0.04
        ):
            return
        last_written_pct = progress
        last_written_ts = now_ts
        _write_progress(
            progress_path,
            {
                "phase": "simulation",
                "progress_percent": round(progress, 2),
                "simulated_minutes": int(step),
                "duration_minutes": duration_value,
                "glucose_mgdl": round(float(glucose_mgdl), 2),
                "message": f"Simulated minute {int(step)} of {duration_value}",
            },
        )

    result = run_demo_preset(
        output_dir=Path(args.output_dir),
        desktop_preset_key=args.workflow_key,
        seed=int(args.seed),
        step_callback=step_callback,
    )
    from iints_desktop.run_bundle import prepare_run_bundle

    bundle = prepare_run_bundle(
        result,
        auto_prepare=not getattr(args, "no_auto_prepare", False),
        ai_review=getattr(args, "ai_review", False),
        ai_model=getattr(args, "ai_model", "ministral-3:8b"),
        ai_host=getattr(args, "ai_host", "http://127.0.0.1:11434"),
        progress=lambda phase, percent, message: _write_progress(
            progress_path, {"phase": phase, "progress_percent": percent, "message": message}
        ),
        cancelled=lambda: cancel_path is not None and cancel_path.exists(),
    )
    _write_progress(
        progress_path,
        {
            "phase": "complete",
            "progress_percent": 100.0,
            "message": "Workflow and research artifacts completed",
        },
    )
    return _ok(
        {
            "run_id": result.run_id,
            "workflow_title": result.workflow_title,
            "preset_name": result.preset_name,
            "seed": result.seed,
            "output_dir": result.output_dir,
            "results_csv": result.results_csv,
            "report_pdf": result.report_pdf,
            "config_path": result.config_path,
            "summary": result.summary,
            "bundle": bundle,
        }
    )


def _preview(args: argparse.Namespace) -> int:
    from iints_desktop.run_bundle import load_run_bundle

    preview = load_results_preview(Path(args.csv), max_rows=int(args.max_rows))
    return _ok(
        {
            "csv_path": preview.csv_path,
            "row_count": preview.row_count,
            "columns": preview.columns,
            "rows": preview.rows,
            "metrics": preview.metrics,
            "graph_path": preview.graph_path,
            "bundle": load_run_bundle(preview.csv_path),
        }
    )


def _compartments(args: argparse.Namespace) -> int:
    timeline = load_compartment_timeline(Path(args.csv), max_points=int(args.max_points))
    return _ok(
        {
            "available": timeline.available,
            "reason": timeline.reason,
            "schema": timeline.schema,
            "times": timeline.times,
            "compartments": timeline.compartments,
            "fluxes": timeline.fluxes,
            "flux_extremes": {
                key: list(value) for key, value in timeline.flux_extremes.items()
            },
            "step_count": timeline.step_count,
            "stride": timeline.stride,
            "plasma_glucose_mgdl": timeline.plasma_glucose_mgdl,
        }
    )


def _history(args: argparse.Namespace) -> int:
    limit = max(1, min(int(args.limit), 200))
    entries = read_run_history(Path(args.output_dir), limit=limit)
    enriched = [
        {
            **asdict(entry),
            "results_csv_exists": bool(entry.results_csv and Path(entry.results_csv).is_file()),
        }
        for entry in entries
    ]
    return _ok(
        {
            "output_dir": Path(args.output_dir).expanduser(),
            "limit": limit,
            "history": enriched,
        }
    )


def _mdmp_certify(args: argparse.Namespace) -> int:
    from iints_desktop.mdmp import create_desktop_mdmp_certificate

    result = create_desktop_mdmp_certificate(
        Path(args.csv),
        quick=not bool(args.full),
        quick_rows=max(1, int(args.quick_rows)),
    )
    return _ok(
        {
            "certificate_path": result.certificate_path,
            "report_path": result.report_path,
            "public_key_path": result.public_key_path,
            "grade": result.grade,
            "compliance_score": result.compliance_score,
            "row_count": result.row_count,
            "quick": not bool(args.full),
        }
    )


def _academic_bundle(args: argparse.Namespace) -> int:
    from iints.research.academic_bundle import build_academic_bundle

    result = build_academic_bundle(
        Path(args.run_dir),
        title=args.title,
        description=args.description,
        creator_name=args.creator,
        creator_orcid=args.orcid,
        license_id=args.license_id,
        source_ids=args.source_id or (),
    )
    return _ok(
        {
            **asdict(result),
            "research_only": True,
            "medical_device": False,
        }
    )


def _ai_check(args: argparse.Namespace) -> int:
    status = check_local_ai(model=args.model, host=args.host)
    return _ok(
        {
            "available": status.available,
            "message": status.message,
            "resolved_model": status.resolved_model,
        }
    )


def _ai_models(args: argparse.Namespace) -> int:
    return _ok({"models": list_local_ai_models(host=args.host)})


def _ai_start(args: argparse.Namespace) -> int:
    result = start_local_ai_stack(
        model=args.model,
        host=args.host,
        pull_missing_model=not bool(args.no_pull),
    )
    return _ok(
        {
            "available": result.available,
            "message": result.message,
            "resolved_model": result.resolved_model,
            "started_process": result.started_process,
            "pulled_model": result.pulled_model,
        }
    )


def _ai_ask(args: argparse.Namespace) -> int:
    answer = ask_local_ai(
        question=args.question,
        model=args.model,
        host=args.host,
        result_csv=args.csv,
    )
    return _ok(
        {
            "answer": answer.answer,
            "model": answer.model,
            "context_used": answer.context_used,
            "policy_violations": list(answer.policy_violations),
            "policy_warnings": list(answer.policy_warnings),
            "policy_action": answer.policy_action,
            "numeric_claim_warnings": list(answer.numeric_claim_warnings),
            "deterministic_metrics": answer.deterministic_metrics or {},
            "suppressed_line_count": answer.suppressed_line_count,
            "suppressed_advice_line_count": answer.suppressed_advice_line_count,
            "interpretation_restricted": answer.interpretation_restricted,
        }
    )


def _medgemma_explain(args: argparse.Namespace) -> int:
    from iints_desktop.medgemma_results import explain_results_with_medgemma

    payload = explain_results_with_medgemma(
        args.csv,
        host=args.host or "http://127.0.0.1:11434",
        model=args.model,
        language=args.language or "nl",
        digest_only=bool(args.digest_only),
        question=args.question,
    )
    return _ok(payload)


def _foundation_arena(args: argparse.Namespace) -> int:
    from iints.research.foundation_arena import run_foundation_model_arena
    out_dir = Path(args.output_dir).expanduser().resolve()
    report = run_foundation_model_arena(
        output_dir=out_dir,
        evaluation_artifacts=args.result,
    )
    return _ok(report.to_dict())


def _glucofm_embed(args: argparse.Namespace) -> int:
    import pandas as pd
    from iints.research.glucofm import embed_cgm_with_glucofm_result

    df = pd.read_csv(args.csv)
    candidates = ["glucose", "cgm", "glucose_mgdl", "glucose_dexcom", "glucose_libre"]
    column = args.glucose_column or next((name for name in candidates if name in df.columns), None)
    if column is None or column not in df.columns:
        raise ValueError("Could not infer glucose column")
    if args.timestamp_column and args.timestamp_column not in df.columns:
        raise ValueError(f"Timestamp column not found: {args.timestamp_column}")
    result = embed_cgm_with_glucofm_result(
        df[column],
        checkpoint=args.checkpoint,
        timestamps=df[args.timestamp_column] if args.timestamp_column else None,
    )
    z_vec = result.embedding
    return _ok({
        "latent_dim": len(z_vec),
        "embedding_preview": [round(float(v), 5) for v in z_vec[:12]],
        "embedding": [round(float(v), 5) for v in z_vec],
        "model": "IINTS GlucoFM v2 independent reproduction",
        "official_google_checkpoint": False,
        "checkpoint_sha256": result.checkpoint_sha256,
        "input_coverage": result.input_coverage,
        "observed_count": result.input_observed_count,
    })


def _glucofm_pretrain(args: argparse.Namespace) -> int:
    from iints.research.glucofm_training import pretrain_glucofm

    result = pretrain_glucofm(
        args.source,
        args.output_dir,
        glucose_column=args.glucose_column,
        timestamp_column=args.timestamp_column,
        subject_column=args.subject_column,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
    )
    return _ok(result.to_dict())


def _cgmacros_cohort(args: argparse.Namespace) -> int:
    from iints.data.cgmacros_downloader import fetch_and_import_cgmacros_pipeline
    out_dir = Path(args.output_dir).expanduser().resolve()
    raw_dir = out_dir / "raw"
    proc_dir = out_dir / "standardized"
    result = fetch_and_import_cgmacros_pipeline(raw_dir=raw_dir, processed_dir=proc_dir, participant_count=args.participants)
    return _ok({
        "subject_count": result.subject_count,
        "meal_count": result.meal_count,
        "time_series_rows": result.time_series_rows,
        "dexcom_readings": result.dexcom_measurements,
        "libre_readings": result.libre_measurements,
        "status_distribution": dict(result.status_distribution),
        "manifest_path": str(result.manifest_path),
    })


def _fda_safety_benchmark(args: argparse.Namespace) -> int:
    from iints.safety.openfda_safety import run_fda_safety_benchmark
    out_dir = Path(args.output_dir).expanduser().resolve()
    report = run_fda_safety_benchmark(output_dir=out_dir)
    return _ok(report.to_dict())


def _foundation_visualize(args: argparse.Namespace) -> int:
    from iints.research.visualizer import generate_all_scientific_visualizations
    out_dir = Path(args.output_dir).expanduser().resolve()
    artifacts = generate_all_scientific_visualizations(output_dir=out_dir)
    return _ok(artifacts.to_dict())


def _eucys_playbook(args: argparse.Namespace) -> int:
    from iints.research.eucys_playbook_generator import generate_complete_eucys_jury_portfolio
    out_dir = Path(args.output_dir).expanduser().resolve()
    portfolio = generate_complete_eucys_jury_portfolio(output_dir=out_dir)
    return _ok(portfolio.to_dict())


_REPO_CHECKOUT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_bridge_path(raw: str, *, prefer_existing: bool = True) -> Path:
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    cwd_path = Path.cwd() / candidate
    repo_has_checkout = (_REPO_CHECKOUT_ROOT / "pyproject.toml").is_file()
    repo_path = _REPO_CHECKOUT_ROOT / candidate
    if prefer_existing:
        if cwd_path.exists():
            return cwd_path.resolve()
        if repo_has_checkout and repo_path.exists():
            return repo_path.resolve()
    if repo_has_checkout and Path.cwd() == Path.home():
        return repo_path.resolve()
    return cwd_path.resolve()


def _df_records(df: Any) -> list[dict[str, Any]]:
    if df is None or getattr(df, "empty", True):
        return []
    cleaned = df.astype(object).where(df.notna(), None)
    return [_json_safe(row) for row in cleaned.to_dict(orient="records")]


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    import pandas as pd

    df = pd.read_csv(path)
    return _df_records(df)


def _forecasting_runtime_capabilities() -> dict[str, Any]:
    from iints.forecasting import ONNX_AVAILABLE, ORT_AVAILABLE, TORCH_AVAILABLE

    torch_version = None
    cuda_available = False
    cuda_device_name = None
    if TORCH_AVAILABLE:
        try:
            import torch

            torch_version = str(torch.__version__)
            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                cuda_device_name = str(torch.cuda.get_device_name(0))
        except Exception:
            pass

    onnx_version = None
    if ONNX_AVAILABLE:
        try:
            import onnx

            onnx_version = str(onnx.__version__)
        except Exception:
            pass

    ort_version = None
    ort_providers: list[str] = []
    if ORT_AVAILABLE:
        try:
            import onnxruntime as ort

            ort_version = str(ort.__version__)
            ort_providers = [str(p) for p in ort.get_available_providers()]
        except Exception:
            pass

    trtexec_path = (
        "/usr/src/tensorrt/bin/trtexec"
        if Path("/usr/src/tensorrt/bin/trtexec").exists()
        else shutil.which("trtexec")
    )
    tegrastats_path = shutil.which("tegrastats")
    return {
        "torch_available": bool(TORCH_AVAILABLE),
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "cuda_device_name": cuda_device_name,
        "onnx_available": bool(ONNX_AVAILABLE),
        "onnx_version": onnx_version,
        "onnxruntime_available": bool(ORT_AVAILABLE),
        "onnxruntime_version": ort_version,
        "onnxruntime_providers": ort_providers,
        "trtexec_available": trtexec_path is not None,
        "trtexec_path": trtexec_path,
        "tegrastats_available": tegrastats_path is not None,
        "tegrastats_path": tegrastats_path,
    }


def _collect_forecasting_study_snapshot(
    study_dir: Path,
    registry_dir: Path | None = None,
) -> dict[str, Any]:
    from iints.forecasting import FORECASTING_DISCLAIMER, ForecastingModelRegistry

    reg_path = registry_dir if registry_dir is not None else (study_dir / "model_registry")
    registry_entries: list[dict[str, Any]] = []
    if reg_path.is_dir():
        reg = ForecastingModelRegistry(reg_path)
        registry_entries = [e.model_dump(mode="json") for e in reg.list_entries()]

    summary_rows = _read_csv_records(study_dir / "all_models_test_summary.csv")
    temporal_grid_rows = _read_csv_records(study_dir / "temporal_interval_grid_summary.csv")
    temporal_paired_rows = _read_csv_records(study_dir / "temporal_horizon_paired_tests.csv")
    temporal_interval_paired_rows = _read_csv_records(study_dir / "temporal_lookback_or_cadence_paired_tests.csv")
    temporal_pi_subject_rows = _read_csv_records(study_dir / "temporal_pi_by_subject.csv")
    temporal_pi_range_rows = _read_csv_records(study_dir / "temporal_pi_by_glycemic_range.csv")
    architecture_cost_rows = _read_csv_records(study_dir / "temporal_architecture_cost_table.csv")
    study_mode = "temporal_interval_sweep" if temporal_grid_rows else "full_neural_study"
    if not summary_rows:
        summary_rows = _read_csv_records(study_dir / "test_pooled_summary.csv")
        if not temporal_grid_rows:
            study_mode = "phase2_baselines" if summary_rows else "empty"

    vs_persistence_rows = _read_csv_records(study_dir / "vs_persistence_paired.csv")
    if not vs_persistence_rows:
        vs_persistence_rows = _read_csv_records(study_dir / "phase2_ridge_vs_persistence_paired.csv")

    vs_ridge_rows = _read_csv_records(study_dir / "vs_ridge_paired.csv")
    glycemic_rows = _read_csv_records(study_dir / "all_models_by_glycemic_range.csv")
    if not glycemic_rows:
        glycemic_rows = _read_csv_records(study_dir / "test_by_glycemic_range.csv")

    seed_rows = _read_csv_records(study_dir / "neural_seed_sensitivity.csv")
    rob_summary_rows = _read_csv_records(study_dir / "robustness" / "robustness_condition_summary.csv")
    rob_paired_rows = _read_csv_records(study_dir / "robustness" / "robustness_paired_degradation.csv")
    rob_cross_rows = _read_csv_records(study_dir / "robustness" / "robustness_cross_model_comparison.csv")
    edge_rows = _read_csv_records(study_dir / "edge_exports" / "edge_benchmark_summary.csv")
    if not edge_rows:
        edge_rows = _read_csv_records(study_dir / "edge_benchmark_summary.csv")

    edge_dir = study_dir / "edge_exports"
    edge_bundles = (
        sorted(str(p.resolve()) for p in edge_dir.glob("*.iints_edge.json"))
        if edge_dir.is_dir()
        else []
    )
    onnx_files = (
        sorted(str(p.resolve()) for p in edge_dir.glob("*.onnx"))
        if edge_dir.is_dir()
        else []
    )

    report_md = study_dir / "NEURAL_FORECASTING_FULL_REPORT.md"
    if not report_md.is_file():
        report_md = study_dir / "TEMPORAL_INTERVAL_RESEARCH_REPORT.md"
    if not report_md.is_file():
        report_md = study_dir / "BASELINE_EVALUATION_REPORT.md"
    dashboard_png = study_dir / "neural_forecasting_dashboard.png"

    is_synthetic: bool | None = None
    dataset_id: str | None = None
    benchmark_tier: str | None = None
    if registry_entries:
        is_synthetic = any(bool(item.get("is_synthetic")) for item in registry_entries)
        dataset_id = str(registry_entries[0].get("dataset_id") or "")
        benchmark_tier = str(registry_entries[0].get("benchmark_tier") or "")
    elif summary_rows:
        raw_syn = summary_rows[0].get("is_synthetic")
        is_synthetic = bool(raw_syn) if raw_syn is not None else None
        dataset_id = str(summary_rows[0].get("dataset") or "")

    return {
        "disclaimer": FORECASTING_DISCLAIMER,
        "research_only": True,
        "medical_device": False,
        "clinical_use": False,
        "capabilities": _forecasting_runtime_capabilities(),
        "study_dir": str(study_dir),
        "registry_dir": str(reg_path),
        "study_loaded": bool(summary_rows or temporal_grid_rows or registry_entries or edge_rows),
        "study_mode": study_mode,
        "dataset_id": dataset_id,
        "benchmark_tier": benchmark_tier,
        "is_synthetic": is_synthetic,
        "registry_entries": registry_entries,
        "summary_table": summary_rows,
        "temporal_grid": temporal_grid_rows,
        "temporal_paired": temporal_paired_rows,
        "temporal_interval_paired": temporal_interval_paired_rows,
        "temporal_pi_by_subject": temporal_pi_subject_rows,
        "temporal_pi_by_range": temporal_pi_range_rows,
        "architecture_costs": architecture_cost_rows,
        "vs_persistence_table": vs_persistence_rows,
        "vs_ridge_table": vs_ridge_rows,
        "by_glycemic_range": glycemic_rows,
        "seed_sensitivity": seed_rows,
        "robustness_summary": rob_summary_rows,
        "robustness_paired": rob_paired_rows,
        "robustness_cross_model": rob_cross_rows,
        "edge_summary": edge_rows,
        "edge_bundles": edge_bundles,
        "onnx_files": onnx_files,
        "report_md_path": str(report_md.resolve()) if report_md.is_file() else None,
        "dashboard_png_path": str(dashboard_png.resolve()) if dashboard_png.is_file() else None,
    }


def _load_forecasting_source_dataset(
    dataset: str,
    data_path: str | None,
    *,
    virtual_subjects: int = 12,
    seed: int = 42,
) -> tuple[Any, Any]:
    from iints.forecasting import (
        load_carelink_benchmark_dataset,
        load_ohiot1dm_dataset,
        load_virtual_benchmark_dataset,
    )

    kind = dataset.strip().lower()
    if kind == "ohiot1dm":
        if not data_path or not data_path.strip():
            raise ValueError(
                "OhioT1DM requires an explicit local XML folder path. "
                "The workbench never substitutes synthetic or CareLink data for OhioT1DM."
            )
        resolved = _resolve_bridge_path(data_path.strip(), prefer_existing=True)
        if not resolved.exists():
            raise FileNotFoundError(
                f"OhioT1DM path does not exist on this computer: {resolved}. "
                "Select your authorized OhioT1DM XML folder or switch explicitly to 'iints_virtual' for software validation."
            )
        return load_ohiot1dm_dataset(resolved)
    if kind == "carelink":
        if not data_path or not data_path.strip():
            raise ValueError("CareLink exploratory validation requires an explicit CSV file path.")
        resolved = _resolve_bridge_path(data_path.strip(), prefer_existing=True)
        if not resolved.is_file():
            raise FileNotFoundError(f"CareLink CSV file not found: {resolved}")
        return load_carelink_benchmark_dataset(resolved)
    if kind == "iints_virtual":
        return load_virtual_benchmark_dataset(n_subjects=max(2, int(virtual_subjects)), seed=int(seed))
    raise ValueError(f"Unsupported forecasting dataset '{dataset}'. Expected ohiot1dm, iints_virtual, or carelink.")


def _forecasting_status(args: argparse.Namespace) -> int:
    study_dir = _resolve_bridge_path(args.study_dir, prefer_existing=True)
    reg_dir = (
        _resolve_bridge_path(args.registry_dir, prefer_existing=True)
        if args.registry_dir
        else None
    )
    with contextlib.redirect_stdout(io.StringIO()):
        snapshot = _collect_forecasting_study_snapshot(study_dir, reg_dir)
    return _ok(snapshot)


def _forecasting_validate_data(args: argparse.Namespace) -> int:
    from iints.forecasting import FORECASTING_DISCLAIMER, WindowSpec, build_partitioned_windows
    from iints.sdk2.reproducibility import sha256_json

    with contextlib.redirect_stdout(io.StringIO()):
        canonical, quality = _load_forecasting_source_dataset(
            args.dataset,
            args.data_path,
            virtual_subjects=args.virtual_subjects,
            seed=args.seed,
        )
        spec = WindowSpec(prediction_horizon_minutes=int(args.horizon_minutes))
        part = build_partitioned_windows(canonical, spec)
        ds_hash = sha256_json(quality.model_dump(mode="json"))

    return _ok(
        {
            "disclaimer": FORECASTING_DISCLAIMER,
            "research_only": True,
            "medical_device": False,
            "clinical_use": False,
            "quality": quality.model_dump(mode="json"),
            "window_spec": {
                "n_input_samples": spec.n_input_samples,
                "sample_interval_minutes": spec.sample_interval_minutes,
                "elapsed_span_minutes": spec.elapsed_span_minutes,
                "prediction_horizon_minutes": spec.prediction_horizon_minutes,
                "validation_fraction": spec.validation_fraction,
            },
            "split_counts": part.split_counts(),
            "dataset_sha256": ds_hash,
        }
    )


def _forecasting_run_baselines(args: argparse.Namespace) -> int:
    from iints.forecasting import ForecastingExperimentConfig, run_phase2_baseline_benchmark

    kind = args.dataset.strip().lower()
    resolved_data = (
        str(_resolve_bridge_path(args.data_path.strip(), prefer_existing=True))
        if args.data_path and args.data_path.strip()
        else None
    )
    out_dir = _resolve_bridge_path(args.output_dir, prefer_existing=False)
    cfg = ForecastingExperimentConfig(
        dataset=kind,  # type: ignore[arg-type]
        prediction_horizon_minutes=int(args.horizon_minutes),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        res = run_phase2_baseline_benchmark(
            dataset=kind,
            data_path=resolved_data,
            output_dir=out_dir,
            config=cfg,
            virtual_subjects=max(2, int(args.virtual_subjects)),
            seed=int(args.seed),
        )
        snapshot = _collect_forecasting_study_snapshot(out_dir)
    if res.get("report_path") and Path(str(res["report_path"])).is_file():
        snapshot["report_md_path"] = str(Path(str(res["report_path"])).resolve())
    snapshot["quality"] = res["quality"].model_dump(mode="json")
    snapshot["split_counts"] = res["windows"].split_counts()
    return _ok(snapshot)


def _render_study_dashboard_and_report(
    out_dir: Path,
    quality: Any,
    seed_tuple: tuple[int, ...],
    tr_out: dict[str, Any],
    rob_out: dict[str, Any] | None,
    edge_rows: list[dict[str, Any]],
) -> None:
    import numpy as np
    import pandas as pd
    from iints.forecasting import FORECASTING_DISCLAIMER

    def _md_table(df: pd.DataFrame) -> str:
        if df is None or df.empty:
            return "_Not executed in this run._"
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, row in df.iterrows():
            vals = [
                f"{row[c]:.3f}" if isinstance(row[c], (float, np.floating)) and math.isfinite(float(row[c])) else str(row[c])
                for c in cols
            ]
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    fig_path = out_dir / "neural_forecasting_dashboard.png"
    has_fig = False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=150)
        fig.patch.set_facecolor("white")
        colors = ["#1b4965", "#2a9d8f", "#ca6702", "#ae2012", "#6c757d", "#3a86ff"]

        ax = axes[0, 0]
        s_ord = tr_out["summary_table"].sort_values("mae")
        ax.barh(s_ord["model_id"], s_ord["mae"], color=colors[: len(s_ord)])
        ax.invert_yaxis()
        ax.set_xlabel("Test MAE (mg/dL) — lower is better")
        ax.set_title("A. Independent Test Accuracy (12-Sample CGM)", fontweight="bold", fontsize=10)
        ax.grid(True, axis="x", alpha=0.25)

        ax = axes[0, 1]
        if rob_out is not None and not rob_out["condition_summary"].empty:
            drop_sub = rob_out["condition_summary"][
                rob_out["condition_summary"]["family"].isin(["clean", "dropout_locf"])
            ]
            for idx, mid in enumerate(dict.fromkeys(drop_sub["model_id"])):
                m_df = drop_sub[drop_sub["model_id"] == mid].sort_values("severity_value")
                ax.plot(
                    m_df["severity_value"],
                    m_df["mean_subject_mae"],
                    marker="o",
                    linewidth=2.0,
                    color=colors[idx % len(colors)],
                    label=mid,
                )
            ax.set_xlabel("CGM Dropout Duration (min, LOCF)")
            ax.set_ylabel("Mean Subject MAE (mg/dL)")
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "Robustness benchmark skipped", ha="center", va="center")
        ax.set_title("B. CGM Signal Dropout Robustness", fontweight="bold", fontsize=10)
        ax.grid(True, alpha=0.25)

        ax = axes[1, 0]
        gly_df = tr_out["by_glycemic_range"]
        if not gly_df.empty:
            strata = ["hypo_lt_70", "target_70_180", "hyper_gt_180"]
            mids = list(dict.fromkeys(gly_df["model_id"]))
            x = np.arange(len(mids))
            width = 0.25
            for j, stratum in enumerate(strata):
                vals = [
                    float(gly_df[(gly_df["model_id"] == m) & (gly_df["glycemic_range"] == stratum)]["mae"].mean())
                    for m in mids
                ]
                ax.bar(x + (j - 1) * width, vals, width=width, label=stratum)
            ax.set_xticks(x)
            ax.set_xticklabels(mids, rotation=15, ha="right", fontsize=8)
            ax.set_ylabel("Test MAE (mg/dL)")
            ax.legend(fontsize=8)
        ax.set_title("C. Glycemic-Range Stratified Test Error", fontweight="bold", fontsize=10)
        ax.grid(True, axis="y", alpha=0.25)

        ax = axes[1, 1]
        if edge_rows:
            e_df = pd.DataFrame(edge_rows)
            xe = np.arange(len(e_df))
            ax.bar(xe - 0.18, e_df["median_latency_ms"], width=0.35, color="#2a9d8f", label="Median (P50) ms")
            ax.bar(xe + 0.18, e_df["p99_latency_ms"], width=0.35, color="#ae2012", label="Tail (P99) ms")
            ax.set_xticks(xe)
            ax.set_xticklabels(e_df["model_id"], rotation=15, ha="right", fontsize=8)
            ax.set_ylabel("Batch-Size-1 Latency (ms)")
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "Edge benchmark skipped", ha="center", va="center")
        ax.set_title("D. Local Edge Inference Latency (Batch Size = 1)", fontweight="bold", fontsize=10)
        ax.grid(True, axis="y", alpha=0.25)

        tag = "SYNTHETIC VALIDATION COHORT" if quality.is_synthetic else "OHIOT1DM COHORT"
        fig.suptitle(
            f"IINTS Neural Forecasting v1 — {tag} [Research Only, clinical_use=False]",
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_path, facecolor="white")
        plt.close(fig)
        has_fig = True
    except Exception:
        has_fig = False

    edge_df = pd.DataFrame(edge_rows) if edge_rows else pd.DataFrame()
    banner = (
        "\n> [!WARNING]\n> **SYNTHETIC SOFTWARE VALIDATION (`is_synthetic=True`)**: "
        "Executed on IINTS Virtual Patient trajectories, NOT human clinical OhioT1DM data.\n"
        if quality.is_synthetic
        else ""
    )
    sections = [
        f"# IINTS Neural Forecasting v1 — Study Report (`{quality.dataset_id}`)",
        f"> **Disclaimer:** {FORECASTING_DISCLAIMER}",
        banner,
        f"![Dashboard]({fig_path.name})" if has_fig else "",
        "## 1. Clean Held-Out Test Comparison",
        _md_table(tr_out["summary_table"]),
        "",
        "### 1B. Paired Subject-Level Comparison vs Persistence & vs Ridge",
        _md_table(tr_out["vs_persistence_table"]),
        "",
        _md_table(tr_out["vs_ridge_table"]),
        "",
        "### 1C. Glycemic-Range Stratified Test Error",
        _md_table(tr_out["by_glycemic_range"]),
        "",
        f"## 2. Multi-Seed Sensitivity (`seeds={list(seed_tuple)}`)",
        _md_table(tr_out["seed_sensitivity"]),
        "",
    ]
    if rob_out is not None:
        sections.extend(
            [
                "## 3. CGM Fault Robustness Benchmark",
                "### 3A. Within-Model Paired Degradation vs Clean",
                _md_table(rob_out["paired_degradation"]),
                "",
                "### 3B. Cross-Model Comparison Under Each Fault",
                _md_table(rob_out["cross_model_comparison"]),
                "",
            ]
        )
    if not edge_df.empty:
        sections.extend(
            [
                "## 4. Edge/ONNX Numerical Parity & Batch-Size-1 Latency Benchmark",
                _md_table(edge_df),
                "",
            ]
        )
    (out_dir / "NEURAL_FORECASTING_FULL_REPORT.md").write_text("\n".join(sections), encoding="utf-8")


def _forecasting_train_study(args: argparse.Namespace) -> int:
    import pandas as pd
    from iints.forecasting import (
        NeuralTrainingConfig,
        WindowSpec,
        benchmark_edge_inference,
        build_partitioned_windows,
        export_model_for_edge,
        run_cgm_robustness_benchmark,
        train_and_compare_all_models,
    )

    seed_list = [int(item.strip()) for item in str(args.seeds).split(",") if item.strip()]
    if not seed_list:
        seed_list = [11, 23, 42]
    seed_tuple = tuple(seed_list[:10])
    out_dir = _resolve_bridge_path(args.output_dir, prefer_existing=False)

    with contextlib.redirect_stdout(io.StringIO()):
        canonical, quality = _load_forecasting_source_dataset(
            args.dataset,
            args.data_path,
            virtual_subjects=args.virtual_subjects,
            seed=args.seed,
        )
        spec = WindowSpec(prediction_horizon_minutes=int(args.horizon_minutes))
        part = build_partitioned_windows(canonical, spec)
        tr_out = train_and_compare_all_models(
            part,
            quality,
            out_dir,
            train_cfg=NeuralTrainingConfig(seeds=seed_tuple, max_epochs=max(1, int(args.epochs))),
        )
        rob_out = None
        if not args.skip_robustness:
            rob_out = run_cgm_robustness_benchmark(
                part.test,
                tr_out["models"],
                is_synthetic=quality.is_synthetic,
                dataset_id=quality.dataset_id,
                output_dir=out_dir / "robustness",
            )
        edge_rows: list[dict[str, Any]] = []
        if not args.skip_edge:
            edge_dir = out_dir / "edge_exports"
            for mid, model in tr_out["models"].items():
                exp = export_model_for_edge(model, edge_dir, reference_windows=part.test.X[:64])
                bench = benchmark_edge_inference(
                    exp["edge_bundle_path"],
                    sample_windows=part.test.X[:128],
                    n_warmup=20,
                    n_runs=200,
                    output_json_path=edge_dir / f"{mid}_benchmark.json",
                )
                edge_rows.append(
                    {
                        "model_id": mid,
                        "onnx_status": exp["onnx_status"],
                        "runtime": bench["runtime"],
                        "max_parity_diff_mgdl": exp["parity"]["max_abs_diff_mgdl"],
                        "parity_passed": exp["parity"]["passed"],
                        "median_latency_ms": bench["median_latency_ms"],
                        "p95_latency_ms": bench["p95_latency_ms"],
                        "p99_latency_ms": bench["p99_latency_ms"],
                        "throughput_preds_per_sec": bench["throughput_preds_per_sec"],
                        "peak_ram_mb": bench["peak_ram_mb"],
                    }
                )
            pd.DataFrame(edge_rows).to_csv(edge_dir / "edge_benchmark_summary.csv", index=False)

        _render_study_dashboard_and_report(out_dir, quality, seed_tuple, tr_out, rob_out, edge_rows)
        snapshot = _collect_forecasting_study_snapshot(out_dir)

    snapshot["quality"] = quality.model_dump(mode="json")
    snapshot["split_counts"] = part.split_counts()
    return _ok(snapshot)


def _forecasting_edge_benchmark(args: argparse.Namespace) -> int:
    from iints.forecasting import (
        FORECASTING_DISCLAIMER,
        benchmark_edge_inference,
        build_tensorrt_command,
    )

    bundle_path = _resolve_bridge_path(args.bundle_path, prefer_existing=True)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Edge artifact not found: {bundle_path}")
    onnx_override: Path | None = None
    if bundle_path.suffix.lower() == ".onnx":
        onnx_override = bundle_path
        sibling_json = bundle_path.with_suffix(".iints_edge.json")
        if not sibling_json.is_file():
            raise FileNotFoundError(
                f"Companion '.iints_edge.json' metadata file not found next to {bundle_path.name}."
            )
        bundle_path = sibling_json
    out_json = (
        _resolve_bridge_path(args.output_json, prefer_existing=False)
        if args.output_json
        else bundle_path.with_name(f"{bundle_path.stem}_benchmark.json")
    )
    with contextlib.redirect_stdout(io.StringIO()):
        from iints.forecasting import load_edge_artifact

        artifact = load_edge_artifact(bundle_path, onnx_path=onnx_override)
        bench = benchmark_edge_inference(
            artifact,
            n_warmup=max(1, int(args.warmup)),
            n_runs=max(10, int(args.runs)),
            idle_power_mw=float(args.idle_power_mw),
            output_json_path=out_json,
        )
        onnx_candidate = (
            onnx_override
            if onnx_override is not None
            else bundle_path.with_name(bundle_path.name.replace(".iints_edge.json", ".onnx"))
        )
        trt_plan = onnx_candidate.with_suffix(".fp16.plan")
        trt_cmd = build_tensorrt_command(onnx_candidate, trt_plan, precision="fp16")

    return _ok(
        {
            "disclaimer": FORECASTING_DISCLAIMER,
            "research_only": True,
            "medical_device": False,
            "clinical_use": False,
            "bundle_path": str(bundle_path),
            "benchmark_json_path": str(out_json),
            "benchmark": bench,
            "jetson_tensorrt_command": " ".join(trt_cmd),
            "jetson_worker_command": (
                f"iints forecasting serve-jetson-worker \"{bundle_path}\" --host 127.0.0.1 --port 8770"
            ),
        }
    )


def _forecasting_predict_window(args: argparse.Namespace) -> int:
    import numpy as np
    from iints.forecasting import (
        FORECASTING_DISCLAIMER,
        ForecastingModelRegistry,
        PersistencePredictor,
        PerturbationSpec,
        perturb_windows,
    )

    raw_vals = [float(item.strip()) for item in str(args.values).split(",") if item.strip()]
    if len(raw_vals) != 12:
        raise ValueError(
            f"Expected exactly 12 five-minute CGM readings (55.0 min elapsed span), received {len(raw_vals)}."
        )
    for idx, val in enumerate(raw_vals):
        if not math.isfinite(val) or val < 20.0 or val > 600.0:
            raise ValueError(
                f"Sample #{idx + 1} ({val}) is outside physiological CGM bounds [20, 600] mg/dL."
            )

    clean_arr = np.asarray([raw_vals], dtype=np.float64)
    pert_family = str(args.perturbation or "clean").strip().lower()
    severity = float(args.severity or 0.0)
    input_quality = "complete"

    with contextlib.redirect_stdout(io.StringIO()):
        if pert_family == "clean" or severity <= 0.0:
            eval_arr = clean_arr.copy()
            pert_label = "Clean unperturbed 12-sample CGM window"
        else:
            if pert_family not in ("dropout_locf", "sensor_noise", "sensor_delay", "compression_pisa"):
                raise ValueError(f"Unsupported perturbation family '{pert_family}'.")
            unit = "mg/dL" if pert_family in ("sensor_noise", "compression_pisa") else "min"
            input_quality = "locf_imputed" if pert_family == "dropout_locf" else "degraded"
            spec = PerturbationSpec(
                condition_id=f"sandbox_{pert_family}_{int(round(severity))}",
                family=pert_family,  # type: ignore[arg-type]
                severity_value=severity,
                input_quality=input_quality,  # type: ignore[arg-type]
            )
            eval_arr, _obs_mask = perturb_windows(clean_arr, spec, seed=42)
            pert_label = f"Interactive sandbox perturbation: {pert_family} ({severity:g} {unit})"

        study_dir = _resolve_bridge_path(args.study_dir, prefer_existing=True)
        reg_dir = study_dir / "model_registry"
        predictions: list[dict[str, Any]] = []
        used_registry = False

        if reg_dir.is_dir():
            reg = ForecastingModelRegistry(reg_dir)
            for entry in reg.list_entries():
                if int(entry.input_length) != 12:
                    continue
                try:
                    model = reg.load_model(entry.model_id)
                    rec_clean = model.predict_records(
                        clean_arr,
                        ["t0"],
                        horizon_minutes=entry.prediction_horizon_minutes,
                        input_qualities=["complete"],
                    )[0]
                    rec_pert = model.predict_records(
                        eval_arr,
                        ["t0"],
                        horizon_minutes=entry.prediction_horizon_minutes,
                        input_qualities=[input_quality],  # type: ignore[list-item]
                    )[0]
                    predictions.append(
                        {
                            "model_id": entry.model_id,
                            "architecture": entry.architecture,
                            "dataset_id": entry.dataset_id,
                            "is_synthetic": entry.is_synthetic,
                            "checkpoint_sha256": entry.checkpoint_sha256,
                            "horizon_minutes": entry.prediction_horizon_minutes,
                            "clean_predicted_mgdl": round(float(rec_clean.predicted_glucose_mgdl), 2),
                            "perturbed_predicted_mgdl": round(float(rec_pert.predicted_glucose_mgdl), 2),
                            "lower_90_mgdl": getattr(rec_pert, "lower_90_mgdl", None),
                            "upper_90_mgdl": getattr(rec_pert, "upper_90_mgdl", None),
                            "delta_mgdl": round(
                                float(rec_pert.predicted_glucose_mgdl - rec_clean.predicted_glucose_mgdl),
                                2,
                            ),
                            "input_quality": rec_pert.input_quality,
                            "clinical_use": False,
                            "source": "research_model",
                        }
                    )
                    used_registry = True
                except Exception:
                    continue

        if not predictions:
            pers = PersistencePredictor()
            pers.fit(clean_arr, np.asarray([raw_vals[-1]], dtype=np.float64))
            rec_clean = pers.predict_records(
                clean_arr,
                ["t0"],
                horizon_minutes=int(args.horizon_minutes),
                input_qualities=["complete"],
            )[0]
            rec_pert = pers.predict_records(
                eval_arr,
                ["t0"],
                horizon_minutes=int(args.horizon_minutes),
                input_qualities=[input_quality],  # type: ignore[list-item]
            )[0]
            predictions.append(
                {
                    "model_id": pers.model_id,
                    "architecture": "persistence",
                    "dataset_id": "analytical_zero_order_hold",
                    "is_synthetic": True,
                    "checkpoint_sha256": "analytical-no-weights",
                    "horizon_minutes": int(args.horizon_minutes),
                    "clean_predicted_mgdl": round(float(rec_clean.predicted_glucose_mgdl), 2),
                    "perturbed_predicted_mgdl": round(float(rec_pert.predicted_glucose_mgdl), 2),
                    "delta_mgdl": round(
                        float(rec_pert.predicted_glucose_mgdl - rec_clean.predicted_glucose_mgdl),
                        2,
                    ),
                    "input_quality": rec_pert.input_quality,
                    "clinical_use": False,
                    "source": "research_model",
                }
            )

    return _ok(
        {
            "disclaimer": FORECASTING_DISCLAIMER,
            "research_only": True,
            "medical_device": False,
            "clinical_use": False,
            "used_registry": used_registry,
            "study_dir": str(study_dir),
            "perturbation": pert_family,
            "severity": severity,
            "perturbation_label": pert_label,
            "input_quality": input_quality,
            "clean_window_mgdl": [round(float(x), 2) for x in clean_arr[0].tolist()],
            "perturbed_window_mgdl": [round(float(x), 2) for x in eval_arr[0].tolist()],
            "sample_offsets_minutes": [-55 + 5 * idx for idx in range(12)],
            "predictions": predictions,
        }
    )


def _interop_status(_args: argparse.Namespace) -> int:
    from iints.interop import list_external_couplings

    return _ok(
        {
            "research_only": True,
            "clinical_use": False,
            "medical_device": False,
            "couplings": list_external_couplings(),
        }
    )


def _interop_uva_padova_patients(args: argparse.Namespace) -> int:
    from iints.interop import list_uva_padova_patients

    pts = list_uva_padova_patients(age_group=args.age_group)
    return _ok(
        {
            "research_only": True,
            "clinical_use": False,
            "medical_device": False,
            "count": len(pts),
            "patients": [p.to_dict() for p in pts],
        }
    )


def _interop_oref_enact(args: argparse.Namespace) -> int:
    import numpy as np
    from iints.forecasting.sdk_bridge import SimulatorV2PredictorBridge
    from iints.interop import compute_openaps_oref1_suggested, parse_openaps_inputs

    glucose_entries = json.loads(Path(args.glucose).read_text(encoding="utf-8"))
    if isinstance(glucose_entries, dict) and "entries" in glucose_entries:
        glucose_entries = glucose_entries["entries"]
    profile_obj = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    iob_entries = json.loads(Path(args.iob).read_text(encoding="utf-8")) if args.iob else None
    if isinstance(iob_entries, dict):
        iob_entries = [iob_entries]
    meal_obj = json.loads(Path(args.meal).read_text(encoding="utf-8")) if args.meal else None

    v2_payload = None
    if not args.no_v2_guard:
        st = parse_openaps_inputs(glucose_entries, profile_obj, iob_entries=iob_entries, meal_data=meal_obj)
        bridge = SimulatorV2PredictorBridge(online_adaptation=False, prediction_mode="median")
        win12 = st["cgm_window_12"]
        rows = [
            [
                float(g),
                max(0.0, float(st["iob_u"])),
                max(0.0, float(st["cob_g"])),
                float(st["isf"]),
                float(st["icr"]),
                float(st["current_basal"]),
                (float(g) - float(win12[i - 1] if i > 0 else g)) / 5.0,
            ]
            for i, g in enumerate(win12)
        ]
        v2_payload = bridge.predict_trajectory(np.asarray([rows], dtype=np.float64))

    suggested = compute_openaps_oref1_suggested(
        glucose_entries,
        profile_obj,
        iob_entries=iob_entries,
        meal_data=meal_obj,
        v2_forecast=v2_payload,
        v2_guard_enabled=not args.no_v2_guard,
    )
    return _ok(
        {
            "research_only": True,
            "clinical_use": False,
            "medical_device": False,
            "suggested": suggested,
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m iints_desktop.tauri_bridge",
        description="JSON bridge used by the experimental Tauri desktop shell.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    remote = subcommands.add_parser("compute-desktop")
    remote.add_argument("--request", required=True)
    def compute_desktop(args):
        from iints_desktop.remote_compute import handle_desktop_compute
        if len(args.request.encode("utf-8")) > 8192:
            raise ValueError("Desktop compute request exceeds 8 KiB.")
        return _ok(handle_desktop_compute(json.loads(args.request)))
    remote.set_defaults(func=compute_desktop)

    status = subcommands.add_parser("status")
    status.set_defaults(func=_status)

    workflows = subcommands.add_parser("workflows")
    workflows.set_defaults(func=_workflows)

    diagnostics = subcommands.add_parser("diagnostics")
    diagnostics.set_defaults(func=_diagnostics)

    update_info = subcommands.add_parser("update-info")
    update_info.add_argument("--app-version")
    update_info.add_argument("--refresh", action="store_true")
    update_info.add_argument("--offline", action="store_true")
    update_info.set_defaults(func=_update_info)

    molecules = subcommands.add_parser("molecules")
    molecules.add_argument("--output-dir", default=None)
    molecules.set_defaults(func=_molecules)

    molecule_pae = subcommands.add_parser("molecule-pae")
    molecule_pae.add_argument(
        "--target",
        required=True,
        choices=(
            "insulin-mutation",
            "glucagon",
            "glut4",
            "insulin-receptor",
            "glucagon-receptor",
        ),
    )
    molecule_pae.add_argument("--output-dir", required=True)
    molecule_pae.set_defaults(func=_molecule_pae)

    evidence = subcommands.add_parser("evidence-connectors")
    evidence.set_defaults(func=_evidence_connectors)

    genomics = subcommands.add_parser("genomics-sim")
    genomics.add_argument("--gene", default="INSR")
    genomics.add_argument("--variant", required=True)
    genomics.add_argument("--output-dir", required=True)
    genomics.add_argument("--duration-minutes", type=int, default=360)
    genomics.set_defaults(func=_genomics_sim)

    tissue = subcommands.add_parser("tissue-stress")
    tissue.add_argument("--muscle-percent", type=float, default=30.0)
    tissue.add_argument("--liver-percent", type=float, default=100.0)
    tissue.add_argument("--output-dir", required=True)
    tissue.set_defaults(func=_tissue_stress)

    mechanistic_status = subcommands.add_parser("mechanistic-status")
    mechanistic_status.set_defaults(func=_mechanistic_status)

    mechanistic_inspect = subcommands.add_parser("mechanistic-inspect")
    mechanistic_inspect.add_argument("--model", required=True)
    mechanistic_inspect.set_defaults(func=_mechanistic_inspect)

    mechanistic_run = subcommands.add_parser("mechanistic-run")
    mechanistic_run.add_argument("--model", required=True)
    mechanistic_run.add_argument("--output-dir", required=True)
    mechanistic_run.add_argument("--start", type=float, default=0.0)
    mechanistic_run.add_argument("--end", type=float, default=1440.0)
    mechanistic_run.add_argument("--points", type=int, default=289)
    mechanistic_run.add_argument("--variable", action="append", default=[])
    mechanistic_run.add_argument("--source-url", default=None)
    mechanistic_run.add_argument("--model-license", default="NOASSERTION")
    mechanistic_run.set_defaults(func=_mechanistic_run)

    cross_scale_status = subcommands.add_parser("cross-scale-status")
    cross_scale_status.set_defaults(func=_cross_scale_status)

    copasi_inspect = subcommands.add_parser("copasi-inspect")
    copasi_inspect.add_argument("--model", required=True)
    copasi_inspect.set_defaults(func=_copasi_inspect)

    copasi_run = subcommands.add_parser("copasi-run")
    copasi_run.add_argument("--model", required=True)
    copasi_run.add_argument("--output-dir", required=True)
    copasi_run.add_argument("--task", default=None)
    copasi_run.add_argument("--timeout-seconds", type=int, default=900)
    copasi_run.add_argument("--allow-external-execution", action="store_true")
    copasi_run.set_defaults(func=_copasi_run)

    cellml_inspect = subcommands.add_parser("cellml-inspect")
    cellml_inspect.add_argument("--model", required=True)
    cellml_inspect.set_defaults(func=_cellml_inspect)

    cellml_validate = subcommands.add_parser("cellml-validate")
    cellml_validate.add_argument("--model", required=True)
    cellml_validate.add_argument("--output-dir", required=True)
    cellml_validate.add_argument("--timeout-seconds", type=int, default=120)
    cellml_validate.set_defaults(func=_cellml_validate)

    fmi_inspect = subcommands.add_parser("fmi-inspect")
    fmi_inspect.add_argument("--model", required=True)
    fmi_inspect.set_defaults(func=_fmi_inspect)

    fmi_run = subcommands.add_parser("fmi-run")
    fmi_run.add_argument("--model", required=True)
    fmi_run.add_argument("--output-dir", required=True)
    fmi_run.add_argument("--start", type=float, default=0.0)
    fmi_run.add_argument("--end", type=float, default=60.0)
    fmi_run.add_argument("--output-interval", type=float, default=0.1)
    fmi_run.add_argument("--variable", action="append", default=[])
    fmi_run.add_argument("--timeout-seconds", type=int, default=300)
    fmi_run.add_argument("--trust-native-code", action="store_true")
    fmi_run.set_defaults(func=_fmi_run)

    binding_query = subcommands.add_parser("binding-query")
    binding_query.add_argument("--uniprot", default="P06213")
    binding_query.add_argument("--output-dir", required=True)
    binding_query.add_argument("--cutoff-nm", type=int, default=10_000)
    binding_query.add_argument("--max-records", type=int, default=5_000)
    binding_query.add_argument("--timeout-seconds", type=int, default=30)
    binding_query.set_defaults(func=_binding_query)

    alphagenome_status_cmd = subcommands.add_parser("alphagenome-status")
    alphagenome_status_cmd.set_defaults(func=_alphagenome_status)

    alphagenome_genes_cmd = subcommands.add_parser("alphagenome-genes")
    alphagenome_genes_cmd.set_defaults(func=_alphagenome_genes)

    alphagenome_query_cmd = subcommands.add_parser("alphagenome-query")
    alphagenome_query_cmd.add_argument("--variant", required=True)
    alphagenome_query_cmd.add_argument("--output-dir", required=True)
    alphagenome_query_cmd.add_argument("--biosample", default=None)
    alphagenome_query_cmd.add_argument("--modalities", default="RNA_SEQ,DNASE,CHIP_TF")
    alphagenome_query_cmd.add_argument("--tf", default=None)
    alphagenome_query_cmd.add_argument("--offline", action="store_true")
    alphagenome_query_cmd.set_defaults(func=_alphagenome_query)

    alphagenome_region_cmd = subcommands.add_parser("alphagenome-region")
    alphagenome_region_cmd.add_argument("--region", required=True)
    alphagenome_region_cmd.add_argument("--output-dir", required=True)
    alphagenome_region_cmd.add_argument("--biosample", default=None)
    alphagenome_region_cmd.add_argument("--modalities", default="RNA_SEQ,DNASE,CHIP_TF")
    alphagenome_region_cmd.add_argument("--tf", default=None)
    alphagenome_region_cmd.add_argument("--min-phred", type=float, default=15.0)
    alphagenome_region_cmd.add_argument("--top-k", type=int, default=20)
    alphagenome_region_cmd.add_argument("--offline", action="store_true")
    alphagenome_region_cmd.set_defaults(func=_alphagenome_region)

    run = subcommands.add_parser("run")
    run.add_argument("--workflow-key", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--progress-file", default=None)
    run.add_argument("--cancel-file", default=None)
    run.add_argument("--no-auto-prepare", action="store_true")
    run.add_argument("--ai-review", action="store_true")
    run.add_argument("--ai-model", default="ministral-3:8b")
    run.add_argument("--ai-host", default="http://127.0.0.1:11434")
    run.set_defaults(func=_run)

    preview = subcommands.add_parser("preview")
    preview.add_argument("--csv", required=True)
    preview.add_argument("--max-rows", type=int, default=80)
    preview.set_defaults(func=_preview)

    compartments = subcommands.add_parser("compartments")
    compartments.add_argument("--csv", required=True)
    compartments.add_argument("--max-points", type=int, default=400)
    compartments.set_defaults(func=_compartments)

    history = subcommands.add_parser("history")
    history.add_argument("--output-dir", required=True)
    history.add_argument("--limit", type=int, default=25)
    history.set_defaults(func=_history)

    mdmp = subcommands.add_parser("mdmp-certify")
    mdmp.add_argument("--csv", required=True)
    mdmp.add_argument("--quick-rows", type=int, default=5000)
    mdmp.add_argument("--full", action="store_true")
    mdmp.set_defaults(func=_mdmp_certify)

    academic = subcommands.add_parser("academic-bundle")
    academic.add_argument("--run-dir", required=True)
    academic.add_argument("--title", default=None)
    academic.add_argument("--description", default=None)
    academic.add_argument("--creator", default=None)
    academic.add_argument("--orcid", default=None)
    academic.add_argument("--license", dest="license_id", default="NOASSERTION")
    academic.add_argument("--source-id", action="append", default=[])
    academic.set_defaults(func=_academic_bundle)

    ai_check = subcommands.add_parser("ai-check")
    ai_check.add_argument("--model", default="ministral-3:8b")
    ai_check.add_argument("--host", default=None)
    ai_check.set_defaults(func=_ai_check)

    ai_models = subcommands.add_parser("ai-models")
    ai_models.add_argument("--host", default=None)
    ai_models.set_defaults(func=_ai_models)

    ai_start = subcommands.add_parser("ai-start")
    ai_start.add_argument("--model", default="ministral-3:8b")
    ai_start.add_argument("--host", default=None)
    ai_start.add_argument("--no-pull", action="store_true")
    ai_start.set_defaults(func=_ai_start)

    ai_ask = subcommands.add_parser("ai-ask")
    ai_ask.add_argument("--question", required=True)
    ai_ask.add_argument("--model", default="ministral-3:8b")
    ai_ask.add_argument("--host", default=None)
    ai_ask.add_argument("--csv", default=None)
    ai_ask.set_defaults(func=_ai_ask)

    mg_explain = subcommands.add_parser("medgemma-explain")
    mg_explain.add_argument("--csv", required=True)
    mg_explain.add_argument("--model", default=None)
    mg_explain.add_argument("--host", default="http://127.0.0.1:11434")
    mg_explain.add_argument("--language", choices=("nl", "en"), default="nl")
    mg_explain.add_argument("--digest-only", action="store_true")
    mg_explain.add_argument("--question", default=None)
    mg_explain.set_defaults(func=_medgemma_explain)

    arena = subcommands.add_parser("foundation-arena")
    arena.add_argument("--output-dir", required=True)
    arena.add_argument("--result", action="append", required=True)
    arena.set_defaults(func=_foundation_arena)

    glucofm = subcommands.add_parser("glucofm-embed")
    glucofm.add_argument("--csv", required=True)
    glucofm.add_argument("--checkpoint", required=True)
    glucofm.add_argument("--glucose-column", default=None)
    glucofm.add_argument("--timestamp-column", default=None)
    glucofm.set_defaults(func=_glucofm_embed)

    glucofm_train = subcommands.add_parser("glucofm-pretrain")
    glucofm_train.add_argument("--source", required=True)
    glucofm_train.add_argument("--output-dir", required=True)
    glucofm_train.add_argument("--glucose-column", default=None)
    glucofm_train.add_argument("--timestamp-column", default=None)
    glucofm_train.add_argument("--subject-column", default="subject_id")
    glucofm_train.add_argument("--epochs", type=int, default=120)
    glucofm_train.add_argument("--batch-size", type=int, default=128)
    glucofm_train.add_argument("--device", default="auto")
    glucofm_train.add_argument("--seed", type=int, default=42)
    glucofm_train.set_defaults(func=_glucofm_pretrain)

    cgmacros = subcommands.add_parser("cgmacros-cohort")
    cgmacros.add_argument("--output-dir", required=True)
    cgmacros.add_argument("--participants", type=int, default=45)
    cgmacros.set_defaults(func=_cgmacros_cohort)

    fda = subcommands.add_parser("fda-safety-benchmark")
    fda.add_argument("--output-dir", required=True)
    fda.set_defaults(func=_fda_safety_benchmark)

    visualize = subcommands.add_parser("foundation-visualize")
    visualize.add_argument("--output-dir", required=True)
    visualize.set_defaults(func=_foundation_visualize)

    eucys = subcommands.add_parser("eucys-playbook")
    eucys.add_argument("--output-dir", required=True)
    eucys.set_defaults(func=_eucys_playbook)

    fc_status = subcommands.add_parser("forecasting-status")
    fc_status.add_argument("--study-dir", default="results/neural_forecasting_v1")
    fc_status.add_argument("--registry-dir", default=None)
    fc_status.set_defaults(func=_forecasting_status)

    fc_validate = subcommands.add_parser("forecasting-validate-data")
    fc_validate.add_argument("--dataset", choices=("ohiot1dm", "iints_virtual", "carelink"), default="iints_virtual")
    fc_validate.add_argument("--data-path", default=None)
    fc_validate.add_argument("--virtual-subjects", type=int, default=12)
    fc_validate.add_argument("--seed", type=int, default=42)
    fc_validate.add_argument("--horizon-minutes", type=int, default=30)
    fc_validate.set_defaults(func=_forecasting_validate_data)

    fc_base = subcommands.add_parser("forecasting-run-baselines")
    fc_base.add_argument("--dataset", choices=("ohiot1dm", "iints_virtual", "carelink"), default="iints_virtual")
    fc_base.add_argument("--data-path", default=None)
    fc_base.add_argument("--output-dir", required=True)
    fc_base.add_argument("--virtual-subjects", type=int, default=12)
    fc_base.add_argument("--seed", type=int, default=42)
    fc_base.add_argument("--horizon-minutes", type=int, default=30)
    fc_base.set_defaults(func=_forecasting_run_baselines)

    fc_train = subcommands.add_parser("forecasting-train-study")
    fc_train.add_argument("--dataset", choices=("ohiot1dm", "iints_virtual", "carelink"), default="iints_virtual")
    fc_train.add_argument("--data-path", default=None)
    fc_train.add_argument("--output-dir", required=True)
    fc_train.add_argument("--seeds", default="11,23,42,67,89")
    fc_train.add_argument("--epochs", type=int, default=35)
    fc_train.add_argument("--virtual-subjects", type=int, default=12)
    fc_train.add_argument("--seed", type=int, default=42)
    fc_train.add_argument("--horizon-minutes", type=int, default=30)
    fc_train.add_argument("--skip-robustness", action="store_true")
    fc_train.add_argument("--skip-edge", action="store_true")
    fc_train.set_defaults(func=_forecasting_train_study)

    fc_edge = subcommands.add_parser("forecasting-edge-benchmark")
    fc_edge.add_argument("--bundle-path", required=True)
    fc_edge.add_argument("--warmup", type=int, default=30)
    fc_edge.add_argument("--runs", type=int, default=300)
    fc_edge.add_argument("--idle-power-mw", type=float, default=0.0)
    fc_edge.add_argument("--output-json", default=None)
    fc_edge.set_defaults(func=_forecasting_edge_benchmark)

    fc_pred = subcommands.add_parser("forecasting-predict-window")
    fc_pred.add_argument("--study-dir", default="results/neural_forecasting_v1")
    fc_pred.add_argument("--values", required=True)
    fc_pred.add_argument("--perturbation", default="clean")
    fc_pred.add_argument("--severity", type=float, default=0.0)
    fc_pred.add_argument("--horizon-minutes", type=int, default=30)
    fc_pred.set_defaults(func=_forecasting_predict_window)

    iop_status = subcommands.add_parser("interop-status")
    iop_status.set_defaults(func=_interop_status)

    iop_uva = subcommands.add_parser("interop-uva-padova-patients")
    iop_uva.add_argument("--age-group", choices=("child", "adolescent", "adult"), default=None)
    iop_uva.set_defaults(func=_interop_uva_padova_patients)

    iop_oref = subcommands.add_parser("interop-oref-enact")
    iop_oref.add_argument("--glucose", required=True)
    iop_oref.add_argument("--profile", required=True)
    iop_oref.add_argument("--iob", default=None)
    iop_oref.add_argument("--meal", default=None)
    iop_oref.add_argument("--no-v2-guard", action="store_true")
    iop_oref.set_defaults(func=_interop_oref_enact)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        return _fail(str(exc), details=traceback.format_exc())


if __name__ == "__main__":
    raise SystemExit(main())
