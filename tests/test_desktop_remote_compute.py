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
    ("edge_benchmark", "edge_benchmark", None),
])
def test_desktop_presets_use_typed_existing_worker_contract(preset, kind, dataset):
    request = remote.DesktopComputeRequest(action="submit", preset=preset, dataset_key="ohio-official", seed=0)
    spec = remote.experiment_for(request)
    assert spec.job_type == kind
    assert spec.seed == 0
    assert spec.clinical_use is False
    assert not spec.plugin_modules
    if dataset:
        assert spec.forecasting.dataset == dataset
        assert spec.forecasting.remote_dataset_key == ("ohio-official" if dataset == "ohiot1dm" else None)
    with pytest.raises(ValueError):
        remote.experiment_for(remote.DesktopComputeRequest(action="submit", preset="ohio_study"))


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
