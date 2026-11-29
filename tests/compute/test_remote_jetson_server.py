"""Automated Security, Fault-Tolerance, Restart-Recovery & E2E Tests for `iints.compute`."""

from __future__ import annotations

import json
from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from iints.cli.cli import app as cli_app
from iints.compute import (
    ComputeClientError,
    ComputeNodeClient,
    ComputeNodeRecord,
    ComputeNodeRegistryFile,
    ComputeSecurityError,
    ComputeWorkerEngine,
    EdgeBenchmarkJobParams,
    ForecastingJobParams,
    RemoteExperimentSpec,
    SQLiteJobStore,
    WorkerSecurityPolicy,
    create_compute_worker_app,
    dump_remote_experiment_yaml,
    load_remote_experiment_yaml,
    resolve_confined_path,
    save_node_registry,
)
from iints.studio.app import create_studio_app


def test_unsafe_yaml_and_path_traversal_blocked(tmp_path: Path) -> None:
    # 1. Unsafe !!python/object tag must be rejected by yaml.safe_load
    malicious_yaml = "!!python/object/apply:os.system ['echo pwned']\n"
    with pytest.raises(Exception):
        load_remote_experiment_yaml(malicious_yaml)

    # 2. Extra unknown fields rejected by strict schema
    with pytest.raises(Exception):
        load_remote_experiment_yaml(
            "schema_version: iints.remote_experiment.v1\n"
            "experiment_name: test_bad\n"
            "shell_command: rm -rf /\n"
        )

    # 3. Path traversal confined strictly within base_dir
    base = tmp_path / "confined"
    base.mkdir()
    ok_file = base / "nested" / "metrics.json"
    ok_file.parent.mkdir()
    ok_file.write_text("{}", encoding="utf-8")
    assert resolve_confined_path(base, "nested/metrics.json") == ok_file.resolve()

    for bad_rel in ("../outside.txt", "nested/../../outside.txt", "/etc/passwd", "C:/Windows/win.ini", ""):
        with pytest.raises(ComputeSecurityError):
            resolve_confined_path(base, bad_rel)


def test_worker_auth_and_security_rejections(tmp_path: Path) -> None:
    token = "super-secret-test-bearer-token-256bit"
    worker_app = create_compute_worker_app(
        tmp_path / "worker_ws",
        auth_token=token,
        node_id="test-jetson-01",
    )
    with TestClient(worker_app) as client:
        # Unauthenticated & wrong-token requests must be rejected
        assert client.get("/v1/capabilities").status_code == 401
        assert (
            client.get("/v1/capabilities", headers={"Authorization": "Bearer wrong-token"}).status_code
            == 403
        )

        headers = {"Authorization": f"Bearer {token}"}
        caps = client.get("/v1/capabilities", headers=headers)
        assert caps.status_code == 200
        assert caps.json()["node_id"] == "test-jetson-01"
        assert caps.json()["clinical_use"] is False

        # Personal CareLink dataset blocked by default server security policy
        carelink_spec = RemoteExperimentSpec(
            experiment_name="forbidden_carelink",
            job_type="forecasting_baselines",
            forecasting=ForecastingJobParams(dataset="carelink"),
        )
        r_cl = client.post(
            "/v1/jobs",
            headers=headers,
            json={"experiment_yaml": dump_remote_experiment_yaml(carelink_spec)},
        )
        assert r_cl.status_code == 403
        assert "CareLink" in r_cl.text

        # Untrusted user plugin modules blocked by default server security policy
        plugin_spec = RemoteExperimentSpec(
            experiment_name="untrusted_plugin",
            job_type="forecasting_baselines",
            plugin_modules=("evil_custom_module",),
        )
        r_pl = client.post(
            "/v1/jobs",
            headers=headers,
            json={"experiment_yaml": dump_remote_experiment_yaml(plugin_spec)},
        )
        assert r_pl.status_code == 403
        assert "plugins are disabled" in r_pl.text

        # Path traversal in job_id or artifact download rejected
        r_trav = client.get("/v1/jobs/job-bad..id", headers=headers)
        assert r_trav.status_code in (400, 404)


def test_restart_recovery_and_disk_preflight(tmp_path: Path) -> None:
    ws = tmp_path / "recovery_ws"
    store = SQLiteJobStore(ws / "jobs.sqlite3", ws / "jobs")
    spec = RemoteExperimentSpec(experiment_name="orphan_test", job_type="forecasting_baselines")
    rec = store.create_job(job_id="job-orphan-001", node_id="jetson-orin-01", spec=spec, spec_sha256="abc123")
    claimed = store.claim_next_queued_job()
    assert claimed is not None and claimed.status == "running"

    # Simulate abrupt power loss & reboot: new engine starts on same SQLite WAL store
    engine = ComputeWorkerEngine(ws, node_id="jetson-orin-01", requeue_on_startup=False)
    try:
        assert "job-orphan-001" in engine.recovered_jobs
        after = engine.store.get_job("job-orphan-001")
        assert after is not None
        assert after.status == "interrupted"
        assert after.recovery_notes is not None
    finally:
        engine.stop()

    # Disk-space preflight check blocks submissions when free space < policy requirement
    impossible_policy = WorkerSecurityPolicy(min_free_disk_gb=499.9)
    # Only enforce if test disk has < 499.9 GiB or test explicit higher threshold via check:
    eng_low = ComputeWorkerEngine(tmp_path / "disk_ws", policy=impossible_policy)
    try:
        free_gb = eng_low.capabilities()["disk"]["free_gb"]
        if free_gb < 499.9:
            with pytest.raises(ComputeSecurityError, match="Disk-space preflight failed"):
                eng_low.submit_spec(spec)
    finally:
        eng_low.stop()


def test_disconnect_reconnect_artifact_integrity_and_cancellation(tmp_path: Path) -> None:
    ws = tmp_path / "async_ws"
    engine = ComputeWorkerEngine(ws, node_id="jetson-sim-01")
    engine.start()
    try:
        node_cfg = ComputeNodeRecord(
            node_id="jetson-sim-01",
            transport="local",
            local_workspace=str(ws),
        )
        # 1. Laptop Session A submits job and immediately disconnects (drops client reference)
        laptop_session_a = ComputeNodeClient(node_cfg, local_engine=engine)
        fast_spec = RemoteExperimentSpec(
            experiment_name="disconnect_survival_demo",
            job_type="edge_benchmark",
            seed=42,
            edge_benchmark=EdgeBenchmarkJobParams(
                architectures=("persistence", "ridge"),
                virtual_subjects=2,
                warmup_runs=5,
                benchmark_runs=20,
            ),
        )
        submitted = laptop_session_a.submit(fast_spec)
        job_id = submitted.job_id
        del laptop_session_a  # Simulate laptop disconnecting while worker executes independently

        # 2. Worker finishes independently in background (allow ample headroom on ARM64 Cortex-A78AE)
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            cur = engine.store.get_job(job_id)
            if cur and cur.status in ("succeeded", "failed", "cancelled"):
                break
            time.sleep(0.25)

        # 3. Laptop Session B reconnects later, checks status, logs, environment & downloads artifacts
        laptop_session_b = ComputeNodeClient(node_cfg, local_engine=engine)
        final_rec = laptop_session_b.status(job_id)
        assert final_rec.status == "succeeded", final_rec.error_summary
        assert final_rec.exit_code == 0
        assert final_rec.environment_summary.get("python_version")
        assert final_rec.artifact_count >= 4

        logs = laptop_session_b.logs(job_id)
        assert "[IINTS-JOB-OK]" in logs["stdout"]

        dl_dir = tmp_path / "downloaded_bundle"
        art_res = laptop_session_b.artifacts(job_id, download_dir=dl_dir)
        assert art_res["integrity"]["verified"] is True
        assert (dl_dir / "environment.json").is_file()
        assert (dl_dir / "spec_frozen.yaml").is_file()
        assert (dl_dir / "artifacts" / "edge_benchmark_summary.csv").is_file()

        # 4. Tamper detection: corrupting a downloaded file must trigger SHA-256 verification failure
        from iints.compute.client import _verify_downloaded_manifest

        (dl_dir / "artifacts" / "edge_benchmark_summary.csv").write_text("tampered,data\n", encoding="utf-8")
        with pytest.raises(ComputeClientError, match="SHA-256 mismatch"):
            _verify_downloaded_manifest(dl_dir)

        # 5. Cancellation test: submit a heavier job and cancel it cleanly
        heavy_spec = RemoteExperimentSpec(
            experiment_name="cancellable_study",
            job_type="forecasting_study",
            forecasting=ForecastingJobParams(
                dataset="iints_virtual",
                virtual_subjects=12,
                seeds=(11, 23, 42),
                max_epochs=60,
                backend="numpy",
            ),
        )
        c_job = laptop_session_b.submit(heavy_spec)
        time.sleep(0.4)
        cancelled = laptop_session_b.cancel(c_job.job_id)
        assert cancelled.status == "cancelled"
    finally:
        engine.stop()


def test_cli_and_studio_shared_compute_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg_file = tmp_path / "compute_nodes.yaml"
    local_ws = tmp_path / "cli_worker_ws"
    monkeypatch.setenv("IINTS_COMPUTE_NODES_FILE", str(reg_file))

    runner = CliRunner()
    res_reg = runner.invoke(
        cli_app,
        [
            "compute",
            "register",
            "local-test-node",
            "--transport",
            "local",
            "--local-workspace",
            str(local_ws),
            "--default",
        ],
    )
    assert res_reg.exit_code == 0, res_reg.output

    res_doc = runner.invoke(cli_app, ["compute", "doctor", "local-test-node", "--json"])
    assert res_doc.exit_code == 0, res_doc.output
    doc_json = json.loads(res_doc.output)
    assert doc_json["reachable"] is True
    assert doc_json["node_id"] == "local-test-node"

    tpl_path = tmp_path / "exp.yaml"
    res_tpl = runner.invoke(
        cli_app,
        ["experiment", "template", "--out", str(tpl_path), "--job-type", "forecasting_baselines"],
    )
    assert res_tpl.exit_code == 0, res_tpl.output

    # Verify Research Studio 2.0 uses the exact same node registry & job submission backend
    studio = create_studio_app(tmp_path / "studio_ws")
    with TestClient(studio) as sclient:
        nodes_resp = sclient.get("/api/compute/nodes")
        assert nodes_resp.status_code == 200
        invalid_target = sclient.post("/api/compute/submit", json={
            "target": "missing-node", "experiment_yaml": "experiment_name: no_execution\n"})
        assert invalid_target.status_code == 422
        assert "Unknown compute target" in invalid_target.json()["detail"]
        assert "local-test-node" in nodes_resp.json()["nodes"]
