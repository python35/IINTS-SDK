"""SQLite WAL Persistent Job Metadata Store for `iints.compute`.

Tracks asynchronous remote jobs, progress updates, PIDs, exit codes, recovery
events, environment snapshots, and SHA-256 artifact manifests with thread-safe
SQLite Write-Ahead Logging (`journal_mode=WAL`) and retention pruning.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Sequence

from iints.compute.contracts import (
    ArtifactEntry,
    JobRecord,
    JobStatus,
    RemoteExperimentSpec,
    utc_now_iso,
    validate_safe_identifier,
)

__all__ = ["SQLiteJobStore"]


class SQLiteJobStore:
    """Persistent SQLite WAL store for research compute jobs and artifact manifests."""

    def __init__(self, db_path: Path, jobs_root: Path) -> None:
        self.db_path = db_path.resolve()
        self.jobs_root = jobs_root.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        experiment_name TEXT NOT NULL,
                        job_type TEXT NOT NULL,
                        status TEXT NOT NULL,
                        node_id TEXT NOT NULL,
                        spec_json TEXT NOT NULL,
                        spec_sha256 TEXT NOT NULL,
                        submitted_utc TEXT NOT NULL,
                        started_utc TEXT,
                        finished_utc TEXT,
                        progress_pct REAL NOT NULL DEFAULT 0.0,
                        progress_message TEXT NOT NULL DEFAULT 'Queued',
                        pid INTEGER,
                        exit_code INTEGER,
                        error_summary TEXT,
                        recovery_notes TEXT,
                        metrics_json TEXT NOT NULL DEFAULT '{}',
                        environment_json TEXT NOT NULL DEFAULT '{}',
                        artifact_count INTEGER NOT NULL DEFAULT 0,
                        artifact_manifest_sha256 TEXT,
                        retry_count INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE INDEX IF NOT EXISTS idx_jobs_status_submitted
                        ON jobs(status, submitted_utc);

                    CREATE TABLE IF NOT EXISTS job_artifacts (
                        job_id TEXT NOT NULL,
                        relative_path TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        sha256 TEXT NOT NULL,
                        PRIMARY KEY (job_id, relative_path),
                        FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                    );
                    """
                )
            finally:
                conn.close()

    def job_dir(self, job_id: str) -> Path:
        safe_id = validate_safe_identifier(job_id, "job_id")
        return (self.jobs_root / safe_id).resolve()

    def create_job(
        self,
        *,
        job_id: str,
        node_id: str,
        spec: RemoteExperimentSpec,
        spec_sha256: str,
    ) -> JobRecord:
        safe_id = validate_safe_identifier(job_id, "job_id")
        now = utc_now_iso()
        spec_json = json.dumps(spec.model_dump(mode="json"), sort_keys=True)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, experiment_name, job_type, status, node_id,
                        spec_json, spec_sha256, submitted_utc, progress_pct, progress_message
                    ) VALUES (?, ?, ?, 'queued', ?, ?, ?, ?, 0.0, 'Queued for execution')
                    """,
                    (
                        safe_id,
                        spec.experiment_name,
                        spec.job_type,
                        node_id,
                        spec_json,
                        spec_sha256,
                        now,
                    ),
                )
            finally:
                conn.close()
        rec = self.get_job(safe_id)
        assert rec is not None
        return rec

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=str(row["job_id"]),
            experiment_name=str(row["experiment_name"]),
            job_type=row["job_type"],
            status=row["status"],
            node_id=str(row["node_id"]),
            spec_sha256=str(row["spec_sha256"]),
            submitted_utc=str(row["submitted_utc"]),
            started_utc=row["started_utc"],
            finished_utc=row["finished_utc"],
            progress_pct=float(row["progress_pct"] or 0.0),
            progress_message=str(row["progress_message"] or ""),
            pid=int(row["pid"]) if row["pid"] is not None else None,
            exit_code=int(row["exit_code"]) if row["exit_code"] is not None else None,
            error_summary=row["error_summary"],
            recovery_notes=row["recovery_notes"],
            metrics_summary=json.loads(row["metrics_json"] or "{}"),
            environment_summary=json.loads(row["environment_json"] or "{}"),
            artifact_count=int(row["artifact_count"] or 0),
            artifact_manifest_sha256=row["artifact_manifest_sha256"],
            clinical_use=False,
        )

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        safe_id = validate_safe_identifier(job_id, "job_id")
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (safe_id,)).fetchone()
                return self._row_to_record(row) if row is not None else None
            finally:
                conn.close()

    def get_job_spec(self, job_id: str) -> Optional[RemoteExperimentSpec]:
        safe_id = validate_safe_identifier(job_id, "job_id")
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT spec_json FROM jobs WHERE job_id = ?", (safe_id,)).fetchone()
                if row is None:
                    return None
                return RemoteExperimentSpec.model_validate(json.loads(row["spec_json"]))
            finally:
                conn.close()

    def list_jobs(self, *, limit: int = 50, status: Optional[str] = None) -> List[JobRecord]:
        with self._lock:
            conn = self._connect()
            try:
                if status:
                    rows = conn.execute(
                        "SELECT * FROM jobs WHERE status = ? ORDER BY submitted_utc DESC, rowid DESC LIMIT ?",
                        (status, max(1, int(limit))),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM jobs ORDER BY submitted_utc DESC, rowid DESC LIMIT ?",
                        (max(1, int(limit)),),
                    ).fetchall()
                return [self._row_to_record(r) for r in rows]
            finally:
                conn.close()

    def claim_next_queued_job(self) -> Optional[JobRecord]:
        """Atomically transition the oldest `queued` job to `running`."""
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute(
                    "SELECT job_id FROM jobs WHERE status = 'queued' ORDER BY submitted_utc ASC, rowid ASC LIMIT 1"
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT;")
                    return None
                jid = str(row["job_id"])
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'running', started_utc = ?, progress_pct = 2.0,
                        progress_message = 'Starting isolated worker process'
                    WHERE job_id = ?
                    """,
                    (now, jid),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()
        return self.get_job(jid)

    def update_progress(
        self,
        job_id: str,
        *,
        progress_pct: Optional[float] = None,
        progress_message: Optional[str] = None,
        pid: Optional[int] = None,
        environment_summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        safe_id = validate_safe_identifier(job_id, "job_id")
        fields: List[str] = []
        vals: List[Any] = []
        if progress_pct is not None:
            fields.append("progress_pct = ?")
            vals.append(float(max(0.0, min(100.0, progress_pct))))
        if progress_message is not None:
            fields.append("progress_message = ?")
            vals.append(str(progress_message)[:500])
        if pid is not None:
            fields.append("pid = ?")
            vals.append(int(pid))
        if environment_summary is not None:
            fields.append("environment_json = ?")
            vals.append(json.dumps(environment_summary, sort_keys=True))
        if not fields:
            return
        vals.append(safe_id)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?", tuple(vals))
            finally:
                conn.close()

    def finalize_job(
        self,
        job_id: str,
        *,
        status: JobStatus,
        exit_code: Optional[int] = None,
        error_summary: Optional[str] = None,
        metrics_summary: Optional[Dict[str, Any]] = None,
        environment_summary: Optional[Dict[str, Any]] = None,
        artifacts: Optional[Sequence[ArtifactEntry]] = None,
        artifact_manifest_sha256: Optional[str] = None,
        progress_message: Optional[str] = None,
    ) -> JobRecord:
        safe_id = validate_safe_identifier(job_id, "job_id")
        now = utc_now_iso()
        art_list = list(artifacts or [])
        pct = 100.0 if status == "succeeded" else None
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                cur_row = conn.execute("SELECT progress_pct, metrics_json, environment_json FROM jobs WHERE job_id = ?", (safe_id,)).fetchone()
                if cur_row is None:
                    conn.execute("ROLLBACK;")
                    raise KeyError(f"Unknown job_id '{safe_id}'.")
                final_pct = pct if pct is not None else float(cur_row["progress_pct"] or 0.0)
                m_json = json.dumps(metrics_summary, sort_keys=True) if metrics_summary is not None else cur_row["metrics_json"]
                e_json = json.dumps(environment_summary, sort_keys=True) if environment_summary is not None else cur_row["environment_json"]
                msg = progress_message or (
                    "Completed successfully" if status == "succeeded" else f"Finished with status={status}"
                )
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, finished_utc = ?, progress_pct = ?, progress_message = ?,
                        pid = NULL, exit_code = ?, error_summary = ?, metrics_json = ?,
                        environment_json = ?, artifact_count = ?, artifact_manifest_sha256 = ?
                    WHERE job_id = ?
                    """,
                    (
                        status,
                        now,
                        final_pct,
                        msg[:500],
                        exit_code,
                        error_summary[:1000] if error_summary else None,
                        m_json,
                        e_json,
                        len(art_list),
                        artifact_manifest_sha256,
                        safe_id,
                    ),
                )
                conn.execute("DELETE FROM job_artifacts WHERE job_id = ?", (safe_id,))
                if art_list:
                    conn.executemany(
                        "INSERT INTO job_artifacts (job_id, relative_path, size_bytes, sha256) VALUES (?, ?, ?, ?)",
                        [(safe_id, a.relative_path, a.size_bytes, a.sha256) for a in art_list],
                    )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()
        rec = self.get_job(safe_id)
        assert rec is not None
        return rec

    def get_artifacts(self, job_id: str) -> List[ArtifactEntry]:
        safe_id = validate_safe_identifier(job_id, "job_id")
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT relative_path, size_bytes, sha256 FROM job_artifacts WHERE job_id = ? ORDER BY relative_path ASC",
                    (safe_id,),
                ).fetchall()
                return [
                    ArtifactEntry(
                        relative_path=str(r["relative_path"]),
                        size_bytes=int(r["size_bytes"]),
                        sha256=str(r["sha256"]),
                    )
                    for r in rows
                ]
            finally:
                conn.close()

    def recover_interrupted_jobs(self, *, requeue: bool = False, max_retries: int = 1) -> List[str]:
        """Recover orphaned `running` jobs after worker crash or OS reboot."""
        now = utc_now_iso()
        recovered: List[str] = []
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT job_id, retry_count FROM jobs WHERE status = 'running'").fetchall()
                for r in rows:
                    jid = str(r["job_id"])
                    retries = int(r["retry_count"] or 0)
                    if requeue and retries < max_retries:
                        conn.execute(
                            """
                            UPDATE jobs
                            SET status = 'queued', pid = NULL, progress_pct = 0.0,
                                progress_message = 'Re-queued automatically after worker restart',
                                recovery_notes = ?, retry_count = ?
                            WHERE job_id = ?
                            """,
                            (f"Auto-requeued at {now} after worker restart (retry {retries + 1}).", retries + 1, jid),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE jobs
                            SET status = 'interrupted', finished_utc = ?, pid = NULL,
                                progress_message = 'Interrupted by worker restart or system reboot',
                                error_summary = 'Worker restarted while job was in running state.',
                                recovery_notes = ?
                            WHERE job_id = ?
                            """,
                            (now, f"Marked interrupted at {now} during startup recovery.", jid),
                        )
                    recovered.append(jid)
            finally:
                conn.close()
        return recovered

    def prune_retained_jobs(self, max_retained: int) -> List[str]:
        """Retain at most `max_retained` terminal jobs, removing oldest terminal directories."""
        terminal = ("succeeded", "failed", "cancelled", "interrupted")
        pruned: List[str] = []
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"SELECT job_id FROM jobs WHERE status IN ({','.join('?' for _ in terminal)}) "
                    "ORDER BY submitted_utc DESC, rowid DESC",
                    terminal,
                ).fetchall()
                if len(rows) <= max_retained:
                    return []
                to_drop = [str(r["job_id"]) for r in rows[max_retained:]]
                for jid in to_drop:
                    conn.execute("DELETE FROM jobs WHERE job_id = ?", (jid,))
                    pruned.append(jid)
            finally:
                conn.close()
        for jid in pruned:
            jdir = self.jobs_root / jid
            if jdir.is_dir():
                shutil.rmtree(jdir, ignore_errors=True)
        return pruned
