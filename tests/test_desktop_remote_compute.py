from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from iints_desktop import remote_compute as remote
from iints.compute.contracts import JobRecord
from iints.sdk2.reproducibility import sha256_file, sha256_json


def job(**overrides):
    return JobRecord.model_validate(dict(job_id="demo-01", experiment_name="desktop_test", node_id="jetson-test",
        job_type="forecasting_baselines", status="succeeded", spec_sha256="a" * 64,
        submitted_utc="2026-11-29T00:00:00Z", **overrides))


@pytest.mark.parametrize("payload", [
    {"action": "shell"}, {"action": "jobs", "node_id": "../secret"},
    {"action": "job", "job_id": "../../job"}, {"action": "submit", "preset": "carelink"},
    {"action": "submit", "seed": -1}, {"action": "submit", "subjects": 0},
    {"action": "submit", "remote_python": "arbitrary command"},
    {"action": "submit", "data_path": "local-patient.csv"},
])
def test_desktop_rejects_non_contract_requests(payload):
    with pytest.raises((ValidationError, ValueError)):
        remote.DesktopComputeRequest.model_validate(payload)


@pytest.mark.parametrize("preset,kind,dataset", [
    ("synthetic_baselines", "forecasting_baselines", "iints_virtual"),
    ("synthetic_study", "forecasting_study", "iints_virtual"),
    ("ohio_study", "forecasting_study", "ohiot1dm"),
    ("synthetic_interval_sweep", "temporal_interval_study", "iints_virtual"),
    ("ohio_interval_sweep", "temporal_interval_study", "ohiot1dm"),
    ("edge_benchmark", "edge_benchmark", None),
])
def test_desktop_presets_use_typed_existing_worker_contract(preset, kind, dataset):
    request = remote.DesktopComputeRequest(
        action="submit",
        preset=preset,
        dataset_key="ohio-official",
        seed=0,
        seed_count=3,
        horizons_minutes=(15, 30, 60, 90),
        history_minutes_list=(30, 60, 120),
        sample_intervals_minutes=(5, 10),
        conformal_level=90,
    )
    spec = remote.experiment_for(request)
    assert spec.job_type == kind
    assert spec.seed == 0
    assert spec.clinical_use is False
    assert not spec.plugin_modules
    if kind == "temporal_interval_study":
        assert spec.temporal_intervals is not None
        assert spec.temporal_intervals.dataset == dataset
        assert spec.temporal_intervals.horizons_minutes == (15, 30, 60, 90)
        assert spec.temporal_intervals.history_minutes_list == (30, 60, 120)
        assert spec.temporal_intervals.sample_intervals_minutes == (5.0, 10.0)
        assert len(spec.temporal_intervals.seeds) == 3
        assert spec.temporal_intervals.remote_dataset_key == ("ohio-official" if dataset == "ohiot1dm" else None)
    elif dataset:
        assert spec.forecasting.dataset == dataset
        assert spec.forecasting.remote_dataset_key == ("ohio-official" if dataset == "ohiot1dm" else None)
    with pytest.raises(ValueError):
        remote.experiment_for(remote.DesktopComputeRequest(action="submit", preset="ohio_study"))
    with pytest.raises(ValueError):
        remote.experiment_for(remote.DesktopComputeRequest(action="submit", preset="ohio_interval_sweep"))


def test_node_listing_does_not_return_transport_secrets(monkeypatch):
    registry = SimpleNamespace(default_node="jetson-test", nodes={"jetson-test": SimpleNamespace(
        node_id="jetson-test", transport="ssh", description="test", remote_token_path="secret-path", ssh_target="private-host")})
    monkeypatch.setattr(remote, "load_node_registry", lambda: registry)
    output = remote.handle_desktop_compute({"action": "nodes"})
    assert output["nodes"] == [{"node_id": "jetson-test", "transport": "ssh", "description": "test"}]
    assert "private-host" not in json.dumps(output)


def test_desktop_node_listing_excludes_ephemeral_local_worker(monkeypatch):
    registry = SimpleNamespace(default_node="local", nodes={
        "local": SimpleNamespace(node_id="local", transport="local", description="ephemeral"),
        "jetson-test": SimpleNamespace(node_id="jetson-test", transport="ssh", description="persistent")})
    monkeypatch.setattr(remote, "load_node_registry", lambda: registry)
    result = remote.handle_desktop_compute({"action": "nodes"})
    assert result["default_node"] == "jetson-test"
    assert [node["node_id"] for node in result["nodes"]] == ["jetson-test"]


def test_desktop_submit_cannot_fall_back_to_ephemeral_local_worker(monkeypatch):
    client = SimpleNamespace(node=SimpleNamespace(transport="local"))
    monkeypatch.setattr(remote, "resolve_compute_client", lambda _: client)
    with pytest.raises(ValueError, match="persistent SSH/HTTP worker"):
        remote.handle_desktop_compute({"action": "submit", "node_id": "local"})


def test_refresh_uses_the_selected_registered_node_and_bounds_logs(monkeypatch):
    calls = []
    record = job()
    client = SimpleNamespace(doctor=lambda: {"reachable": True}, list_jobs=lambda **kw: [record],
        status=lambda name: record, logs=lambda name, **kw: calls.append((name, kw)) or {"stdout": "ok"})
    monkeypatch.setattr(remote, "resolve_compute_client", lambda node: calls.append(node) or client)
    result = remote.handle_desktop_compute({"action": "refresh", "node_id": "jetson-test", "job_id": "demo-01"})
    assert calls == ["jetson-test", ("demo-01", {"tail_bytes": 65536})]
    assert result["selected"]["job"]["job_id"] == "demo-01"


@pytest.mark.parametrize("status", ["succeeded", "failed", "cancelled"])
def test_cancel_refuses_terminal_jobs(monkeypatch, status):
    record = job().model_copy(update={"status": status})
    client = SimpleNamespace(status=lambda _: record)
    monkeypatch.setattr(remote, "resolve_compute_client", lambda _: client)
    with pytest.raises(ValueError, match="no longer"):
        remote.handle_desktop_compute({"action": "cancel", "job_id": "demo-01"})


def test_cancel_calls_only_the_explicit_active_job(monkeypatch):
    record = job().model_copy(update={"status": "running"})
    calls = []
    client = SimpleNamespace(node=SimpleNamespace(node_id="jetson-test"), status=lambda _: record,
                             cancel=lambda name: calls.append(name) or record)
    monkeypatch.setattr(remote, "resolve_compute_client", lambda _: client)
    remote.handle_desktop_compute({"action": "cancel", "job_id": "demo-01"})
    assert calls == ["demo-01"]


@pytest.mark.parametrize("bad", [None, "digest", "missing_manifest", "unlisted", "size", "registry_escape", "registry_checksum"])
def test_download_requires_advertised_manifest_and_quarantines_failures(tmp_path, monkeypatch, bad):
    holder = {}
    def download(job_id, *, download_dir):
        artifact = download_dir / "artifacts" / "test_pooled_summary.csv"
        artifact.parent.mkdir()
        artifact.write_text("model_id,mae\npersistence,5\n", encoding="utf-8")
        manifest = {"artifacts": [{"relative_path": "artifacts/test_pooled_summary.csv",
            "sha256": sha256_file(artifact), "size_bytes": artifact.stat().st_size + (1 if bad == "size" else 0)}]}
        if bad in ("registry_escape", "registry_checksum"):
            registry = artifact.parent / "model_registry"
            registry.mkdir()
            ckpt = registry / "model.checkpoint.json"
            ckpt.write_text("{}")
            index = registry / "registry_index.json"
            index.write_text(json.dumps([{"checkpoint_file": "../../outside.json" if bad == "registry_escape" else ckpt.name,
                                         "checkpoint_sha256": "0" * 64}]))
            for path in (ckpt, index):
                manifest["artifacts"].append({"relative_path": path.relative_to(download_dir).as_posix(),
                    "sha256": sha256_file(path), "size_bytes": path.stat().st_size})
        digest = sha256_json(manifest)
        if bad == "digest": digest = "0" * 64
        holder["record"].artifact_manifest_sha256 = digest
        manifest["manifest_sha256"] = digest
        (download_dir / "artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if bad == "unlisted": (artifact.parent / "extra.csv").write_text("not verified")
        return {"artifact_manifest_sha256": digest, "integrity": {"verified": bad != "missing_manifest"}}
    record = job(artifact_manifest_sha256="a" * 64)
    holder["record"] = record
    client = SimpleNamespace(node=SimpleNamespace(node_id="jetson-test"), status=lambda _: record, artifacts=download)
    monkeypatch.setattr(remote, "resolve_compute_client", lambda _: client)
    payload = {"action": "download", "node_id": "jetson-test", "job_id": "demo-01", "output_dir": str(tmp_path)}
    if bad:
        expected = ValueError if bad == "registry_escape" else remote.ComputeClientError
        with pytest.raises(expected): remote.handle_desktop_compute(payload)
        assert list(tmp_path.iterdir()) == []
    else:
        result = remote.handle_desktop_compute(payload)
        assert result["integrity"]["verified"] is True
        assert Path(result["study_dir"]).joinpath("test_pooled_summary.csv").is_file()
        assert not list(tmp_path.glob(".partial-*"))


def test_download_never_starts_for_a_running_job(tmp_path):
    with pytest.raises(ValueError, match="Only succeeded"):
        remote._download(None, remote.DesktopComputeRequest(action="download", output_dir=str(tmp_path)),
                         job().model_copy(update={"status": "running"}))
    assert list(tmp_path.iterdir()) == []


def test_temporal_interval_sweep_multi_horizon_lookback_and_cadence(tmp_path: Path):
    from iints.forecasting import (
        TemporalIntervalConfig,
        load_virtual_benchmark_dataset,
        optimal_tcn_dilations,
        run_temporal_interval_study,
    )

    # Verify TCN dilations scale dynamically for 120-min (24-step) and 180-min (36-step) lookback windows
    for length in (12, 24, 36, 48):
        d1, d2 = optimal_tcn_dilations(length, kernel_size=3)
        receptive_field = 1 + 4 * (d1 + d2)
        assert receptive_field >= length

    canonical, quality = load_virtual_benchmark_dataset(n_subjects=2, train_days=2.5, test_days=1.5, seed=21)
    cfg = TemporalIntervalConfig(
        horizons_minutes=(15, 45),
        history_minutes_list=(30, 60),
        sample_intervals_minutes=(5.0, 10.0),
        architectures=("persistence", "ridge", "tcn"),
        seeds=(11,),
        conformal_alpha=0.10,
        max_epochs=2,
        backend="numpy",
        export_edge=False,
    )
    res = run_temporal_interval_study(canonical, quality, tmp_path / "sweep", cfg=cfg)
    grid = res["grid_summary"]
    assert not grid.empty
    assert set(grid["horizon_minutes"].tolist()) == {15, 45}
    assert set(grid["sample_interval_minutes"].tolist()) == {5.0, 10.0}
    assert "mean_interval_width_mgdl" in grid.columns
    assert "empirical_coverage_pct" in grid.columns
    assert "matched_n_samples" in grid.columns
    assert "window_availability_pct" in grid.columns
    assert "n_parameters" in grid.columns
    assert (tmp_path / "sweep" / "TEMPORAL_INTERVAL_RESEARCH_REPORT.md").is_file()
    assert (tmp_path / "sweep" / "temporal_lookback_or_cadence_paired_tests.csv").is_file()
    assert (tmp_path / "sweep" / "temporal_pi_by_subject.csv").is_file()
    assert (tmp_path / "sweep" / "temporal_pi_by_glycemic_range.csv").is_file()
    assert (tmp_path / "sweep" / "temporal_architecture_cost_table.csv").is_file()


def test_common_origin_intersection_and_disjoint_conformal_calibration(tmp_path: Path):
    import numpy as np
    from iints.forecasting import (
        TemporalIntervalConfig,
        WindowSpec,
        build_partitioned_windows,
        intersect_common_origin_splits,
        load_virtual_benchmark_dataset,
        run_temporal_interval_study,
        split_validation_for_calibration,
    )

    canonical, quality = load_virtual_benchmark_dataset(n_subjects=3, train_days=3.0, test_days=2.0, seed=7)
    # Inject a 25-minute gap in the held-out test split of every subject so 120m lookback loses more post-gap windows than 30m
    gapped_frames = []
    for (sid, sp), grp in canonical.groupby(["subject_id", "source_split"], sort=False):
        grp_s = grp.sort_values("timestamp").reset_index(drop=True)
        if sp == "test" and len(grp_s) > 60:
            grp_s = grp_s.drop(index=[30, 31, 32, 33, 34]).reset_index(drop=True)
        gapped_frames.append(grp_s)
    import pandas as pd

    gapped = pd.concat(gapped_frames, ignore_index=True)

    parts = {
        hist: build_partitioned_windows(
            gapped,
            WindowSpec.from_intervals(history_minutes=hist, prediction_horizon_minutes=30, sample_interval_minutes=5.0),
        )
        for hist in (30, 60, 120)
    }
    # Full test window counts strictly decrease with longer lookbacks after gaps
    assert len(parts[30].test) > len(parts[120].test)

    # Common-origin intersection aligns all three lookbacks to 100% identical (subject_id, origin_ts, y)
    matched = intersect_common_origin_splits({h: p.test for h, p in parts.items()})
    assert len(matched[30]) == len(matched[60]) == len(matched[120]) > 0
    assert np.array_equal(matched[30].subject_ids, matched[60].subject_ids)
    assert np.array_equal(matched[60].subject_ids, matched[120].subject_ids)
    assert np.array_equal(matched[30].origin_ts, matched[60].origin_ts)
    assert np.array_equal(matched[60].origin_ts, matched[120].origin_ts)
    np.testing.assert_allclose(matched[30].y, matched[60].y)
    np.testing.assert_allclose(matched[60].y, matched[120].y)

    # Disjoint embargoed validation split: val_cal windows start strictly after max(val_tune.target_ts) per subject
    val_tune, val_cal, purged = split_validation_for_calibration(parts[60].val, calibration_fraction=0.50)
    assert len(val_tune) > 0 and len(val_cal) > 0 and purged >= 0
    for sid in set(val_tune.subject_ids):
        max_tune_target = max(t for s, t in zip(val_tune.subject_ids, val_tune.target_ts) if s == sid)
        min_cal_start = min(w for s, w in zip(val_cal.subject_ids, val_cal.window_start_ts) if s == sid)
        assert min_cal_start > max_tune_target

    # End-to-end 4-architecture study on gapped data verifies identical matched_n_samples and exact parameter counts
    cfg = TemporalIntervalConfig(
        horizons_minutes=(30,),
        history_minutes_list=(30, 60, 120),
        sample_intervals_minutes=(5.0,),
        architectures=("persistence", "ridge", "gru", "tcn"),
        seeds=(11,),
        conformal_alpha=0.10,
        max_epochs=2,
        backend="numpy",
        export_edge=False,
    )
    out = run_temporal_interval_study(gapped, quality, tmp_path / "matched_study", cfg=cfg)
    g_df = out["grid_summary"]
    assert len(set(g_df["matched_n_samples"].tolist())) == 1
    costs = out["architecture_costs"]
    assert set(costs["model_id"].tolist()) == {
        "iints-persistence-glucose-v1",
        "iints-ridge-glucose-v1",
        "iints-gru-glucose-v1",
        "iints-tcn-glucose-v1",
    }
    pers_params = costs[costs["model_id"] == "iints-persistence-glucose-v1"]["n_parameters"].tolist()
    assert all(p == 0 for p in pers_params)
    ridge_60 = costs[(costs["model_id"] == "iints-ridge-glucose-v1") & (costs["history_minutes"] == 60)]["n_parameters"].iloc[0]
    assert int(ridge_60) == 13  # intercept + 12 lag weights
