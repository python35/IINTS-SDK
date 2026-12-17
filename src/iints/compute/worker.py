"""Persistent Single-GPU Research Worker Engine & Authenticated FastAPI Service.

Implements Phases 3, 4, and 6:
- Cryptographic Bearer-token authentication (`hmac.compare_digest`, `0600` token file).
- Single active GPU job queue (`max_concurrent_jobs=1` default) backed by SQLite WAL.
- Crash & reboot recovery (`recover_interrupted_jobs`) on startup.
- Disk-space preflight check before accepting jobs.
- Isolated subprocess execution with bounded log rotation, wall-clock timeout,
  RSS memory ceiling enforcement, and clean `SIGTERM`/`SIGKILL` cancellation.
- Strict path-confined artifact download & `.tar.gz` bundle streaming.
"""

from __future__ import annotations

import contextlib
import hmac
import io
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from iints.compute.capabilities import check_disk_space_preflight, probe_compute_capabilities
from iints.compute.contracts import (
    COMPUTE_DISCLAIMER,
    ArtifactEntry,
    ComputeSecurityError,
    JobRecord,
    RemoteExperimentSpec,
    WorkerSecurityPolicy,
    dump_remote_experiment_yaml,
    load_remote_experiment_yaml,
    resolve_confined_path,
    validate_safe_identifier,
)
from iints.compute.store import SQLiteJobStore
from iints.sdk2.reproducibility import sha256_json

__all__ = [
    "ensure_worker_token",
    "ComputeWorkerEngine",
    "create_compute_worker_app",
]


def ensure_worker_token(token_path: Path) -> str:
    """Load or generate a 256-bit Bearer token with `0600` owner-only permissions."""
    env_tok = os.environ.get("IINTS_WORKER_TOKEN", "").strip()
    if env_tok:
        if len(env_tok) < 16:
            raise ValueError("IINTS_WORKER_TOKEN must be at least 16 characters long.")
        return env_tok

    resolved = token_path.expanduser().resolve()
    if resolved.is_file():
        tok = resolved.read_text(encoding="utf-8").strip()
        if len(tok) >= 16:
            try:
                os.chmod(resolved, 0o600)
            except OSError:
                pass
            return tok

    resolved.parent.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_urlsafe(32)
    resolved.write_text(tok + "\n", encoding="utf-8")
    try:
        os.chmod(resolved, 0o600)
    except OSError:
        pass
    return tok


def _pump_bounded_stream(
    pipe: Any,
    log_path: Path,
    max_bytes: int,
) -> None:
    """Stream child stdout/stderr to `log_path` with simple `.1` rotation at `max_bytes`."""
    if pipe is None:
        return
    written = log_path.stat().st_size if log_path.exists() else 0
    f = log_path.open("ab")
    try:
        while True:
            chunk = pipe.read(4096)
            if not chunk:
                break
            if written + len(chunk) > max_bytes:
                f.close()
                rotated = log_path.with_suffix(log_path.suffix + ".1")
                if rotated.exists():
                    rotated.unlink(missing_ok=True)
                if log_path.exists():
                    log_path.replace(rotated)
                f = log_path.open("wb")
                written = 0
            f.write(chunk)
            f.flush()
            written += len(chunk)
    except Exception:
        pass
    finally:
        try:
            f.close()
        except Exception:
            pass


def _terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    try:
        import psutil

        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
        for ch in children:
            try:
                ch.terminate()
            except Exception:
                pass
        parent.terminate()
        _, alive = psutil.wait_procs([parent, *children], timeout=2.5)
        for p in alive:
            try:
                p.kill()
            except Exception:
                pass
    except Exception:
        try:
            killpg_fn = getattr(os, "killpg", None)
            getpgid_fn = getattr(os, "getpgid", None)
            if os.name != "nt" and callable(killpg_fn) and callable(getpgid_fn):
                killpg_fn(getpgid_fn(proc.pid), signal.SIGTERM)
            else:
                proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _process_tree_rss_mb(pid: int) -> float:
    try:
        import psutil

        parent = psutil.Process(pid)
        total = parent.memory_info().rss
        for ch in parent.children(recursive=True):
            try:
                total += ch.memory_info().rss
            except Exception:
                pass
        return total / (1024.0**2)
    except Exception:
        return 0.0


class ComputeWorkerEngine:
    """Asynchronous SQLite-backed experiment worker with single-GPU serialization."""

    def __init__(
        self,
        workspace_dir: Path | str,
        *,
        node_id: Optional[str] = None,
        policy: Optional[WorkerSecurityPolicy] = None,
        requeue_on_startup: bool = False,
        poll_interval_seconds: float = 0.25,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).expanduser().resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_root = self.workspace_dir / "jobs"
        self.db_path = self.workspace_dir / "jobs.sqlite3"
        self.policy_path = self.workspace_dir / "worker_policy.json"

        self.policy = policy or self._load_or_init_policy()
        self.policy_path.write_text(
            json.dumps(self.policy.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self.node_id = validate_safe_identifier(node_id or os.environ.get("IINTS_NODE_ID") or "jetson-orin-01", "node_id")
        self.store = SQLiteJobStore(self.db_path, self.jobs_root)
        self.poll_interval_seconds = max(0.05, float(poll_interval_seconds))

        self.recovered_jobs = self.store.recover_interrupted_jobs(requeue=requeue_on_startup)
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_job_id: Optional[str] = None
        self._active_proc: Optional[subprocess.Popen[bytes]] = None
        self._cancel_requested: set[str] = set()
        self._worker_thread: Optional[threading.Thread] = None

    def _load_or_init_policy(self) -> WorkerSecurityPolicy:
        if self.policy_path.is_file():
            return WorkerSecurityPolicy.model_validate(
                json.loads(self.policy_path.read_text(encoding="utf-8"))
            )
        default_aliases: Dict[str, str] = {}
        jetson_ohio = Path.home() / "datasets" / "OhioT1DM-volledig"
        if jetson_ohio.is_dir():
            default_aliases["ohiot1dm"] = str(jetson_ohio.resolve())
            default_aliases["ohiot1dm_official"] = str(jetson_ohio.resolve())
        return WorkerSecurityPolicy(dataset_aliases=default_aliases)

    def start(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._run_loop,
            name=f"iints-worker-{self.node_id}",
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        with self._proc_lock:
            if self._active_proc is not None:
                _terminate_process_tree(self._active_proc)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout)

    def capabilities(self) -> Dict[str, Any]:
        caps = probe_compute_capabilities(self.workspace_dir, node_id=self.node_id)
        caps["worker"] = {
            "workspace_dir": str(self.workspace_dir),
            "active_job_id": self._active_job_id,
            "recovered_on_startup": list(self.recovered_jobs),
            "max_concurrent_gpu_jobs": 1,
            "security_policy": {
                "allow_personal_exploratory_data": self.policy.allow_personal_exploratory_data,
                "allow_user_plugins": self.policy.allow_user_plugins,
                "min_free_disk_gb": self.policy.min_free_disk_gb,
                "max_job_timeout_seconds": self.policy.max_job_timeout_seconds,
                "max_job_memory_mb": self.policy.max_job_memory_mb,
                "registered_dataset_aliases": sorted(self.policy.dataset_aliases.keys()),
            },
        }
        return caps

    def submit_yaml(self, yaml_text_or_path: str | Path) -> JobRecord:
        spec, canonical_yaml = load_remote_experiment_yaml(yaml_text_or_path)
        return self.submit_spec(spec, canonical_yaml=canonical_yaml)

    def submit_spec(
        self,
        spec: RemoteExperimentSpec,
        *,
        canonical_yaml: Optional[str] = None,
    ) -> JobRecord:
        self.policy.validate_submission(spec)
        disk = check_disk_space_preflight(self.workspace_dir, min_free_gb=self.policy.min_free_disk_gb)
        if not disk["passed"]:
            raise ComputeSecurityError(
                f"Disk-space preflight failed: {disk['free_gb']:.2f} GiB free < "
                f"required {disk['required_free_gb']:.2f} GiB."
            )

        ts_compact = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        job_id = f"job-{ts_compact}-{uuid.uuid4().hex[:8]}"
        spec_sha = sha256_json(spec.model_dump(mode="json"))

        jdir = self.store.job_dir(job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        (jdir / "artifacts").mkdir(parents=True, exist_ok=True)
        frozen_text = canonical_yaml or dump_remote_experiment_yaml(spec)
        (jdir / "spec_frozen.yaml").write_text(frozen_text, encoding="utf-8")

        rec = self.store.create_job(
            job_id=job_id,
            node_id=self.node_id,
            spec=spec,
            spec_sha256=spec_sha,
        )
        self.store.prune_retained_jobs(self.policy.max_retained_jobs)
        self._wake_event.set()
        return rec

    def cancel_job(self, job_id: str) -> JobRecord:
        rec = self.store.get_job(job_id)
        if rec is None:
            raise KeyError(f"Unknown job_id '{job_id}'.")
        if rec.status == "queued":
            return self.store.finalize_job(
                rec.job_id,
                status="cancelled",
                error_summary="Cancelled by user before execution started.",
                progress_message="Cancelled while queued",
            )
        if rec.status == "running":
            with self._proc_lock:
                self._cancel_requested.add(rec.job_id)
                if self._active_job_id == rec.job_id and self._active_proc is not None:
                    _terminate_process_tree(self._active_proc)
            # Wait briefly for loop to finalize
            for _ in range(30):
                updated = self.store.get_job(rec.job_id)
                if updated and updated.status != "running":
                    return updated
                time.sleep(0.05)
        updated = self.store.get_job(rec.job_id)
        assert updated is not None
        return updated

    def read_logs(self, job_id: str, *, tail_bytes: int = 65536) -> Dict[str, Any]:
        rec = self.store.get_job(job_id)
        if rec is None:
            raise KeyError(f"Unknown job_id '{job_id}'.")
        jdir = self.store.job_dir(rec.job_id)

        def _tail(p: Path) -> str:
            if not p.is_file():
                return ""
            size = p.stat().st_size
            with p.open("rb") as fh:
                if size > tail_bytes:
                    fh.seek(size - tail_bytes)
                return fh.read().decode("utf-8", errors="replace")

        return {
            "job_id": rec.job_id,
            "status": rec.status,
            "stdout": _tail(jdir / "stdout.log"),
            "stderr": _tail(jdir / "stderr.log"),
        }

    def resolve_artifact_file(self, job_id: str, relative_path: str) -> Path:
        rec = self.store.get_job(job_id)
        if rec is None:
            raise KeyError(f"Unknown job_id '{job_id}'.")
        jdir = self.store.job_dir(rec.job_id)
        target = resolve_confined_path(jdir, relative_path)
        if not target.is_file():
            raise FileNotFoundError(f"Artifact '{relative_path}' not found in job '{rec.job_id}'.")
        return target

    def build_bundle_tar_bytes(self, job_id: str) -> bytes:
        rec = self.store.get_job(job_id)
        if rec is None:
            raise KeyError(f"Unknown job_id '{job_id}'.")
        jdir = self.store.job_dir(rec.job_id)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for item in sorted(jdir.rglob("*")):
                if item.is_file() and not item.name.startswith(".progress"):
                    rel = item.relative_to(jdir).as_posix()
                    tar.add(item, arcname=rel)
        return buf.getvalue()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            claimed = self.store.claim_next_queued_job()
            if claimed is None:
                self._wake_event.wait(timeout=self.poll_interval_seconds)
                self._wake_event.clear()
                continue
            self._execute_claimed_job(claimed)

    def _execute_claimed_job(self, job: JobRecord) -> None:
        spec = self.store.get_job_spec(job.job_id)
        if spec is None:
            self.store.finalize_job(job.job_id, status="failed", error_summary="Missing job spec in SQLite.")
            return

        jdir = self.store.job_dir(job.job_id)
        stdout_log = jdir / "stdout.log"
        stderr_log = jdir / "stderr.log"

        src_root = str(Path(__file__).resolve().parents[2])
        child_env = dict(os.environ)
        existing_pp = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root
        child_env.pop("IINTS_WORKER_TOKEN", None)  # Never leak daemon auth token into experiment child env

        cmd = [
            sys.executable,
            "-m",
            "iints.compute.job_runner",
            "--job-dir",
            str(jdir),
            "--expected-spec-sha256",
            job.spec_sha256,
            "--policy-file",
            str(self.policy_path),
            "--node-id",
            self.node_id,
        ]
        popen_kwargs: Dict[str, Any] = {
            "cwd": str(jdir),
            "env": child_env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True

        with self._proc_lock:
            if job.job_id in self._cancel_requested:
                self._cancel_requested.discard(job.job_id)
                self.store.finalize_job(job.job_id, status="cancelled", error_summary="Cancelled prior to spawn.")
                return
            proc = subprocess.Popen(cmd, **popen_kwargs)  # noqa: S603
            self._active_job_id = job.job_id
            self._active_proc = proc

        self.store.update_progress(job.job_id, pid=proc.pid, progress_pct=4.0, progress_message="Running child process")

        t_out = threading.Thread(
            target=_pump_bounded_stream,
            args=(proc.stdout, stdout_log, self.policy.max_log_bytes_per_stream),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_pump_bounded_stream,
            args=(proc.stderr, stderr_log, self.policy.max_log_bytes_per_stream),
            daemon=True,
        )
        t_out.start()
        t_err.start()

        start_monotonic = time.monotonic()
        timed_out = False
        mem_exceeded = False

        while proc.poll() is None:
            if self._stop_event.is_set():
                _terminate_process_tree(proc)
                break
            elapsed = time.monotonic() - start_monotonic
            if elapsed > float(spec.timeout_seconds):
                timed_out = True
                _terminate_process_tree(proc)
                break
            rss_mb = _process_tree_rss_mb(proc.pid)
            if rss_mb > float(spec.max_memory_mb):
                mem_exceeded = True
                _terminate_process_tree(proc)
                break

            prog_file = jdir / "progress.json"
            if prog_file.is_file():
                try:
                    pdata = json.loads(prog_file.read_text(encoding="utf-8"))
                    self.store.update_progress(
                        job.job_id,
                        progress_pct=float(pdata.get("progress_pct", 5.0)),
                        progress_message=str(pdata.get("progress_message", "Running")),
                    )
                except Exception:
                    pass
            time.sleep(0.2)

        rc = proc.wait()
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

        with self._proc_lock:
            was_cancelled = job.job_id in self._cancel_requested
            self._cancel_requested.discard(job.job_id)
            self._active_job_id = None
            self._active_proc = None

        env_summary: Dict[str, Any] = {}
        env_path = jdir / "environment.json"
        if env_path.is_file():
            try:
                env_summary = json.loads(env_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        metrics_summary: Dict[str, Any] = {}
        res_path = jdir / "result_summary.json"
        if res_path.is_file():
            try:
                metrics_summary = json.loads(res_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        artifacts: List[ArtifactEntry] = []
        manifest_sha: Optional[str] = None
        man_path = jdir / "artifact_manifest.json"
        if man_path.is_file():
            try:
                mdata = json.loads(man_path.read_text(encoding="utf-8"))
                artifacts = [ArtifactEntry.model_validate(a) for a in mdata.get("artifacts", [])]
                manifest_sha = mdata.get("manifest_sha256")
            except Exception:
                pass

        if self._stop_event.is_set() and not was_cancelled and rc != 0:
            self.store.finalize_job(
                job.job_id,
                status="interrupted",
                exit_code=rc,
                error_summary="Worker shutting down during execution.",
                environment_summary=env_summary,
                progress_message="Interrupted by worker shutdown",
            )
            return

        if was_cancelled:
            self.store.finalize_job(
                job.job_id,
                status="cancelled",
                exit_code=rc,
                error_summary="Cancelled by user request.",
                environment_summary=env_summary,
                progress_message="Cancelled",
            )
            return

        if timed_out:
            self.store.finalize_job(
                job.job_id,
                status="failed",
                exit_code=rc,
                error_summary=f"Job exceeded timeout_seconds={spec.timeout_seconds}s and was terminated.",
                environment_summary=env_summary,
                progress_message="Timed out",
            )
            return

        if mem_exceeded:
            self.store.finalize_job(
                job.job_id,
                status="failed",
                exit_code=rc,
                error_summary=f"Job exceeded max_memory_mb={spec.max_memory_mb} MiB ceiling and was terminated.",
                environment_summary=env_summary,
                progress_message="Memory limit exceeded",
            )
            return

        if rc == 0:
            self.store.finalize_job(
                job.job_id,
                status="succeeded",
                exit_code=0,
                metrics_summary=metrics_summary,
                environment_summary=env_summary,
                artifacts=artifacts,
                artifact_manifest_sha256=manifest_sha,
                progress_message="Completed successfully",
            )
        else:
            err_msg = f"Child runner exited with code {rc}."
            err_file = jdir / "error.json"
            if err_file.is_file():
                try:
                    err_msg = str(json.loads(err_file.read_text(encoding="utf-8")).get("error", err_msg))
                except Exception:
                    pass
            self.store.finalize_job(
                job.job_id,
                status="failed",
                exit_code=rc,
                error_summary=err_msg,
                environment_summary=env_summary,
                artifacts=artifacts,
                artifact_manifest_sha256=manifest_sha,
                progress_message="Failed",
            )


class SubmitJobPayload(BaseModel):
    experiment_yaml: str


def create_compute_worker_app(
    workspace_dir: Path | str,
    *,
    auth_token: Optional[str] = None,
    token_path: Optional[Path] = None,
    node_id: Optional[str] = None,
    policy: Optional[WorkerSecurityPolicy] = None,
    requeue_on_startup: bool = False,
) -> FastAPI:
    """Create the private, Bearer-token-authenticated IINTS Compute Worker FastAPI app."""
    ws = Path(workspace_dir).expanduser().resolve()
    resolved_token = auth_token or ensure_worker_token(
        token_path or (Path.home() / ".config" / "iints" / "worker.token")
    )
    engine = ComputeWorkerEngine(
        ws,
        node_id=node_id,
        policy=policy,
        requeue_on_startup=requeue_on_startup,
    )
    engine.start()

    def _verify_auth(authorization: Optional[str] = Header(default=None)) -> None:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer authentication token.")
        supplied = authorization[len("Bearer ") :].strip()
        if not hmac.compare_digest(supplied.encode("utf-8"), resolved_token.encode("utf-8")):
            raise HTTPException(status_code=403, detail="Invalid Bearer authentication token.")

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            engine.stop()

    app = FastAPI(
        title=f"IINTS Remote Research Worker ({engine.node_id})",
        description=COMPUTE_DISCLAIMER,
        version="2.0.0",
        lifespan=_lifespan,
    )
    app.state.engine = engine

    @app.get("/v1/capabilities", dependencies=[Depends(_verify_auth)])
    def get_capabilities() -> Dict[str, Any]:
        return engine.capabilities()

    @app.post("/v1/jobs", dependencies=[Depends(_verify_auth)])
    def post_job(payload: SubmitJobPayload) -> Dict[str, Any]:
        try:
            rec = engine.submit_yaml(payload.experiment_yaml)
            return rec.model_dump(mode="json")
        except ComputeSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.get("/v1/jobs", dependencies=[Depends(_verify_auth)])
    def list_jobs(
        limit: int = Query(default=50, ge=1, le=500),
        status: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        jobs = engine.store.list_jobs(limit=limit, status=status)
        return {"node_id": engine.node_id, "jobs": [j.model_dump(mode="json") for j in jobs]}

    @app.get("/v1/jobs/{job_id}", dependencies=[Depends(_verify_auth)])
    def get_job(job_id: str) -> Dict[str, Any]:
        try:
            rec = engine.store.get_job(job_id)
        except ComputeSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return rec.model_dump(mode="json")

    @app.post("/v1/jobs/{job_id}/cancel", dependencies=[Depends(_verify_auth)])
    def cancel_job(job_id: str) -> Dict[str, Any]:
        try:
            rec = engine.cancel_job(job_id)
            return rec.model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ComputeSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/jobs/{job_id}/logs", dependencies=[Depends(_verify_auth)])
    def get_logs(job_id: str, tail_bytes: int = Query(default=65536, ge=256, le=2_000_000)) -> Dict[str, Any]:
        try:
            return engine.read_logs(job_id, tail_bytes=tail_bytes)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ComputeSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/jobs/{job_id}/artifacts", dependencies=[Depends(_verify_auth)])
    def get_artifacts(job_id: str) -> Dict[str, Any]:
        try:
            rec = engine.store.get_job(job_id)
        except ComputeSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        entries = engine.store.get_artifacts(job_id)
        return {
            "job_id": rec.job_id,
            "artifact_manifest_sha256": rec.artifact_manifest_sha256,
            "artifacts": [a.model_dump(mode="json") for a in entries],
        }

    @app.get("/v1/jobs/{job_id}/bundle.tar.gz", dependencies=[Depends(_verify_auth)])
    def download_bundle(job_id: str) -> StreamingResponse:
        try:
            data = engine.build_bundle_tar_bytes(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ComputeSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return StreamingResponse(
            io.BytesIO(data),
            media_type="application/gzip",
            headers={"Content-Disposition": f'attachment; filename="{job_id}.tar.gz"'},
        )

    @app.get("/v1/jobs/{job_id}/artifacts/{rel_path:path}", dependencies=[Depends(_verify_auth)])
    def download_single_artifact(job_id: str, rel_path: str) -> FileResponse:
        try:
            fpath = engine.resolve_artifact_file(job_id, rel_path)
            return FileResponse(fpath)
        except ComputeSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app
