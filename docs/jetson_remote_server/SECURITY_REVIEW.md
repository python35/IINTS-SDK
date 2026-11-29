# Security Review — IINTS Remote Jetson AI Research Server

## 1. Threat Model & Attack Surface

The Jetson Orin Nano resides on a residential network while experiments are submitted remotely from university/roaming networks. Primary risks mitigated by `iints.compute`:

| Threat | Mitigation Implemented | Verification Test |
| --- | --- | --- |
| Public network exposure / port scanning | Zero router port-forwarding; FastAPI daemon binds strictly to `127.0.0.1:8775` and is reached over Tailscale + SSH (`iints.compute.ssh_bridge`). | Verified via `ss -tulpn` (`127.0.0.1:8775` only). |
| Unauthenticated local process access | Mandatory 256-bit Bearer token (`secrets.token_urlsafe(32)`, `0600` permissions) verified with constant-time `hmac.compare_digest` on every `/v1/*` endpoint; stripped from child `os.environ`. | `test_worker_auth_and_security_rejections` (`401`/`403`). |
| Arbitrary remote shell / code execution | No shell execution endpoint exists. Only 5 schema-validated `PermittedJobType` workflows are accepted; `ssh_bridge` passes JSON via `stdin` with zero bash string interpolation; `allow_user_plugins=False` by default. | `test_worker_auth_and_security_rejections`. |
| Unsafe YAML deserialization / YAML bombs | Exclusive use of `yaml.safe_load` + 256 KiB payload size ceiling + Pydantic `ConfigDict(extra="forbid")`. `!!python/object` tags fail immediately. | `test_unsafe_yaml_and_path_traversal_blocked`. |
| Path traversal on artifact download / tar extraction | `validate_safe_identifier` regex (`^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$` without `..`) + `resolve_confined_path()` enforcing `candidate.resolve().relative_to(root)` on both server file serving and client `.tar.gz` extraction. | `test_unsafe_yaml_and_path_traversal_blocked`. |
| Leakage of personal medical exports (`CareLink`) | `WorkerSecurityPolicy(allow_personal_exploratory_data=False)` rejects `dataset: carelink` submissions with `403 Forbidden`; datasets on disk are referenced only through server-controlled `dataset_aliases` (never raw client file paths). | `test_worker_auth_and_security_rejections`. |
| GPU OOM / runaway jobs / disk exhaustion | Single-GPU FIFO queue (`max_concurrent_gpu_jobs=1`), disk preflight (`min_free_disk_gb`), per-job wall-clock `timeout_seconds`, process-tree RSS monitor (`max_memory_mb`), systemd `MemoryMax=5600M`, `.1` log rotation, and terminal job retention pruning. | `test_timeout_cancellation_and_disk_preflight`. |
| Post-hoc config or artifact tampering | Canonical `spec_frozen.yaml` SHA-256 verified by `job_runner` before execution; `artifact_manifest.json` records per-file and manifest SHA-256 verified automatically by `ComputeNodeClient.artifacts(download_dir=...)`. | `test_disconnect_reconnect_and_tamper_detection`. |
| Clinical misuse | Every `JobRecord`, capability report, and `PredictionRecord` carries `clinical_use=False` and `COMPUTE_DISCLAIMER`; zero pump/serial actuation paths are imported or reachable from `iints.compute`. | Enforced at schema level (`Literal[False]`). |

## 2. Residual Operational Recommendations

1. Run `bash ~/setup_jetson_tailscale.sh` after verifying SSH-key login to set `PasswordAuthentication no` in `/etc/ssh/sshd_config.d/90-iints-jetson.conf` (left under explicit user control per Phase 2 policy).
2. Enable Tailscale ACL tags (`tag:research-laptop` -> `tag:jetson-worker:22`) if multiple users ever join the Tailnet.
