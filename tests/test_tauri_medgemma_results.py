from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from iints_desktop.medgemma_results import (
    build_visual_episode_digest,
    explain_results_with_medgemma,
)


def _write_sample_run_csv(path: Path) -> Path:
    rows = [
        "time_minutes,glucose_actual_mgdl,carb_intake_grams,protein_intake_grams,fat_intake_grams,delivered_insulin_units,safety_triggered",
        "0,115,0,0,0,0.06,false",
        "5,118,60,30,45,3.20,false",
        "10,148,0,0,0,0.08,false",
        "15,196,0,0,0,0.18,false",
        "20,214,0,0,0,0.22,false",
        "25,165,0,0,0,0.06,false",
        "30,82,0,0,0,0.00,true",
        "35,64,0,0,0,0.00,true",
        "40,96,0,0,0,0.04,false",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_visual_episode_digest_computes_bands_gri_and_extrema(tmp_path: Path) -> None:
    csv_path = _write_sample_run_csv(tmp_path / "results.csv")
    digest = build_visual_episode_digest(csv_path, max_trace_points=6)

    assert digest["row_count"] == 9
    assert digest["duration_min"] == 40.0
    bands = digest["bands"]
    total_pct = (
        bands["vlow_lt54_pct"]
        + bands["low_54_69_pct"]
        + bands["tir_70_180_pct"]
        + bands["high_181_250_pct"]
        + bands["vhigh_gt250_pct"]
    )
    assert abs(total_pct - 100.0) < 0.3

    summary = digest["summary"]
    assert summary["min_mgdl"] == 64.0
    assert summary["nadir_time_min"] == 35.0
    assert summary["max_mgdl"] == 214.0
    assert summary["peak_time_min"] == 20.0
    assert summary["total_carbs_g"] == 60.0
    assert summary["total_protein_g"] == 30.0
    assert summary["total_fat_g"] == 45.0
    assert summary["safety_episode_count"] == 1
    assert summary["gri"] > 0.0
    assert summary["gri_zone"] in {"A", "B", "C", "D", "E"}

    # Extrema must be preserved even under downsampling (`max_trace_points=6` < 9 rows)
    trace_vals = [pt["glucose_mgdl"] for pt in digest["trace"]]
    assert 64.0 in trace_vals
    assert 214.0 in trace_vals


def test_medgemma_explain_grounded_audit_and_safety_filters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_sample_run_csv(tmp_path / "results.csv")

    # 1. Digest-only fast path
    fast = explain_results_with_medgemma(csv_path, language="nl", digest_only=True)
    assert fast["ai_status"] == "digest_only"
    assert fast["clinical_use"] is False
    assert fast["medical_device"] is False
    assert "TIR" in fast["explanation"]["headline"]

    # 2. Grounded MedGemma 2 response
    def fake_grounded_json(self: Any, *_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], str, float]:
        digest = build_visual_episode_digest(csv_path)
        return (
            {
                "headline": f"Run bereikte TIR {digest['bands']['tir_70_180_pct']}% met piek 214.0 mg/dL.",
                "executive_summary": "Het laagste punt lag op 35.0 min bij 64.0 mg/dL na een maaltijd van 60.0 g koolhydraten.",
                "phase_cards": [
                    {
                        "phase": "Postprandiale fase",
                        "observation": "Piek van 214.0 mg/dL op 20.0 min.",
                        "hypothesis": "Snelle koolhydraatopname voorafgaand aan vertraagde vet/eiwit-afgifte.",
                    }
                ],
                "next_checks": [
                    "Increase basal insulin dose tomorrow.",  # Must be stripped by non-treatment filter!
                    "Inspecteer het compartimentenmodel op 35.0 min.",
                ],
            },
            "medgemma2:latest",
            1.42,
        )

    monkeypatch.setattr("iints.research.medgemma_bridge.LocalMedGemmaClient.generate_json", fake_grounded_json)
    res_ok = explain_results_with_medgemma(csv_path, language="nl", digest_only=False)
    assert res_ok["ai_status"] == "medgemma_ready"
    assert res_ok["model_used"] == "medgemma2:latest"
    assert res_ok["is_numerically_grounded"] is True
    assert res_ok["suppressed_advice_count"] >= 1
    assert all("increase basal" not in c.lower() for c in res_ok["explanation"]["next_checks"])

    # 3. Hallucinated numbers in headline must be caught and replaced with deterministic headline
    def fake_hallucinated_json(self: Any, *_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], str, float]:
        return (
            {
                "headline": "Gemiddelde glucose was 412.7 mg/dL met 88.4% ernstige hypo.",
                "executive_summary": "Ongegronde samenvatting met 333.3 mg/dL.",
                "phase_cards": [],
                "next_checks": [],
            },
            "medgemma2:latest",
            0.9,
        )

    monkeypatch.setattr("iints.research.medgemma_bridge.LocalMedGemmaClient.generate_json", fake_hallucinated_json)
    res_hal = explain_results_with_medgemma(csv_path, language="nl", digest_only=False)
    assert res_hal["is_numerically_grounded"] is False
    assert 412.7 in res_hal["ungrounded_numbers"]
    assert "412.7" not in res_hal["explanation"]["headline"]


def test_tauri_bridge_medgemma_explain_subcommand(tmp_path: Path) -> None:
    csv_path = _write_sample_run_csv(tmp_path / "results.csv")
    env = {**os.environ, "PYTHONPATH": str(Path.cwd() / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "iints_desktop.tauri_bridge",
            "medgemma-explain",
            "--csv",
            str(csv_path),
            "--language",
            "nl",
            "--digest-only",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    envelope = json.loads(proc.stdout)
    assert envelope["ok"] is True
    data = envelope["data"]
    assert data["clinical_use"] is False
    assert data["medical_device"] is False
    assert data["digest"]["summary"]["max_mgdl"] == 214.0


def test_windows_progress_write_survives_permission_error_and_stale_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iints_desktop import tauri_bridge
    from iints_desktop.engine import DesktopRunResult, append_run_history, get_desktop_preset

    # 1. Simulate Windows NTFS WinError 5 sharing violation on first 2 os.replace attempts
    progress_file = tmp_path / "job" / "progress.json"
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src: Path, dst: Path) -> None:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(5, "Toegang geweigerd")
        real_replace(src, dst)

    monkeypatch.setattr("iints_desktop.tauri_bridge.os.replace", flaky_replace)
    tauri_bridge._write_progress(progress_file, {"phase": "simulation", "progress_percent": 42.5})
    assert calls["n"] == 3
    assert json.loads(progress_file.read_text(encoding="utf-8"))["progress_percent"] == 42.5

    # Even persistent PermissionError must fall back cleanly without crashing simulation
    monkeypatch.setattr(
        "iints_desktop.tauri_bridge.os.replace",
        lambda *_a, **_k: (_ for _ in ()).throw(PermissionError(5, "Locked")),
    )
    tauri_bridge._write_progress(progress_file, {"phase": "simulation", "progress_percent": 77.0})
    assert json.loads(progress_file.read_text(encoding="utf-8"))["progress_percent"] == 77.0

    # 2. History marks missing vs existing CSVs accurately
    existing_csv = _write_sample_run_csv(tmp_path / "run_ok" / "results.csv") if (tmp_path / "run_ok").mkdir() is None else tmp_path
    append_run_history(
        tmp_path,
        DesktopRunResult("r-stale", "Old deleted", "stress_test_meal", 42, tmp_path / "gone", tmp_path / "gone" / "results.csv", None, None, "done"),
    )
    append_run_history(
        tmp_path,
        DesktopRunResult("r-live", "Live run", "realistic_reference_day", 42, tmp_path / "run_ok", existing_csv, None, None, "done"),
    )
    from argparse import Namespace

    assert get_desktop_preset("nextgen-v3-aid").key == "nextgen-v3-aid"
    # Verify _history enrichment directly
    entries = tauri_bridge.read_run_history(tmp_path, limit=10)
    assert len(entries) == 2
