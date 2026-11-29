"""Typer CLI subcommands for `iints compute` and `iints experiment` (Remote Jetson AI Research Server)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from iints.compute import (
    ComputeClientError,
    ComputeNodeRecord,
    PermittedJobType,
    RemoteExperimentSpec,
    TransportMode,
    create_compute_worker_app,
    dump_remote_experiment_yaml,
    load_node_registry,
    resolve_compute_client,
    save_node_registry,
)

compute_app = typer.Typer(
    help="Manage IINTS compute nodes (NVIDIA Jetson Orin Nano, SSH/Tailscale workers & diagnostics)."
)
experiment_app = typer.Typer(
    help="Submit, monitor, cancel, and retrieve research experiments across IINTS compute nodes."
)
console = Console()


@compute_app.command("nodes")
def cmd_compute_nodes(
    registry_file: Optional[Path] = typer.Option(None, "--registry-file", help="Custom compute_nodes.yaml path."),
) -> None:
    """List registered compute nodes and default execution target."""
    reg = load_node_registry(registry_file)
    table = Table(title="IINTS Compute Nodes")
    table.add_column("Node ID", style="cyan")
    table.add_column("Default", justify="center")
    table.add_column("Transport", style="green")
    table.add_column("Endpoint / SSH Target")
    table.add_column("Description")
    for nid, node in sorted(reg.nodes.items()):
        endpoint = (
            node.ssh_target
            if node.transport == "ssh"
            else (node.http_url if node.transport == "http" else node.local_workspace or "local")
        )
        table.add_row(
            nid,
            "*" if reg.default_node == nid else "",
            node.transport,
            str(endpoint or "—"),
            node.description,
        )
    console.print(table)


@compute_app.command("register")
def cmd_compute_register(
    node_id: str = typer.Argument(..., help="Unique node ID (e.g. jetson-orin-01)."),
    transport: TransportMode = typer.Option("ssh", "--transport", "-t", help="Transport: ssh | http | local."),
    ssh_target: Optional[str] = typer.Option(
        None, "--ssh-target", help="SSH user@host or alias (e.g. rune@100.96.212.49 or jetson-orin-01)."
    ),
    ssh_port: int = typer.Option(22, "--ssh-port"),
    remote_python: str = typer.Option("~/.venv-jetson/bin/python", "--remote-python"),
    remote_worker_url: str = typer.Option("http://127.0.0.1:8775", "--remote-worker-url"),
    remote_token_path: str = typer.Option("~/.config/iints/worker.token", "--remote-token-path"),
    http_url: Optional[str] = typer.Option(None, "--http-url"),
    local_workspace: Optional[Path] = typer.Option(None, "--local-workspace"),
    description: str = typer.Option("NVIDIA Jetson Orin Nano AI Research Worker", "--description"),
    set_default: bool = typer.Option(True, "--default/--no-default", help="Set as default compute target."),
    registry_file: Optional[Path] = typer.Option(None, "--registry-file"),
) -> None:
    """Register or update a compute node in `~/.iints/compute_nodes.yaml`."""
    reg = load_node_registry(registry_file)
    rec = ComputeNodeRecord(
        node_id=node_id,
        transport=transport,
        ssh_target=ssh_target,
        ssh_port=ssh_port,
        remote_python=remote_python,
        remote_worker_url=remote_worker_url,
        remote_token_path=remote_token_path,
        http_url=http_url,
        local_workspace=str(local_workspace.resolve()) if local_workspace else None,
        description=description,
    )
    reg.nodes[rec.node_id] = rec
    if set_default or not reg.default_node:
        reg.default_node = rec.node_id
    saved_path = save_node_registry(reg, registry_file)
    console.print(
        f"[bold green]Registered compute node:[/bold green] {rec.node_id} ({rec.transport}) -> {saved_path}"
    )


@compute_app.command("doctor")
def cmd_compute_doctor(
    node_id: Optional[str] = typer.Argument(None, help="Target node ID (defaults to active default node)."),
    as_json: bool = typer.Option(False, "--json", help="Emit raw JSON capability report."),
    registry_file: Optional[Path] = typer.Option(None, "--registry-file"),
) -> None:
    """Verify connectivity, authentication, GPU/CUDA/TensorRT runtimes, disk space, and worker health."""
    try:
        client = resolve_compute_client(node_id, registry_path=registry_file)
        report = client.doctor()
    except Exception as exc:
        console.print(f"[bold red]Compute doctor failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if as_json:
        console.print_json(data=report)
        return

    caps = report["capabilities"]
    pt = caps.get("pytorch", {})
    ort = caps.get("onnxruntime", {})
    trt = caps.get("tensorrt", {})
    disk = caps.get("disk", {})
    mem = caps.get("memory", {})
    tegra = caps.get("tegrastats_live", {}) or {}

    table = Table(title=f"Compute Node Doctor — {report['node_id']} ({report['transport']}, RTT {report['roundtrip_ms']} ms)")
    table.add_column("Subsystem", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details")

    table.add_row("Host / Architecture", "OK", f"{caps.get('hostname')} | {caps.get('os')} {caps.get('arch')} | {caps.get('board_model') or 'workstation'}")
    table.add_row("JetPack / L4T", "OK" if caps.get("jetpack_l4t_release") else "INFO", str(caps.get("jetpack_l4t_release") or "Non-Jetson host"))
    table.add_row("IINTS SDK", "OK", f"v{caps.get('iints_sdk_version')} (git {caps.get('iints_git_commit') or 'installed'}) | Python {caps.get('python_version')}")
    table.add_row(
        "PyTorch CUDA",
        "OK" if pt.get("cuda_available") else "CPU-ONLY",
        f"v{pt.get('version', 'none')} | cuda={pt.get('cuda_available')} | device={pt.get('device_name')} | free={pt.get('gpu_memory_free_mb')} MiB",
    )
    table.add_row(
        "ONNX Runtime",
        "OK" if ort.get("installed") else "MISSING",
        f"v{ort.get('version', 'none')} | providers={ort.get('providers', [])}",
    )
    table.add_row(
        "TensorRT",
        "OK" if trt.get("available") else "UNAVAILABLE",
        f"py={trt.get('python_version')} | trtexec={trt.get('trtexec_path')}",
    )
    table.add_row(
        "System RAM & NVMe Disk",
        "OK" if disk.get("passed") else "LOW-DISK",
        f"RAM avail={mem.get('ram_available_mb')}/{mem.get('ram_total_mb')} MiB | Disk free={disk.get('free_gb')}/{disk.get('total_gb')} GiB",
    )
    table.add_row(
        "Jetson tegrastats",
        "OK" if caps.get("tegrastats_available") else "N/A",
        f"VDD_IN={tegra.get('vdd_in_mw')} mW | GPU={tegra.get('gpu_util_pct')}% | Temp={tegra.get('gpu_temp_c')}°C",
    )
    console.print(table)


@compute_app.command("serve-worker")
def cmd_compute_serve_worker(
    workspace: Path = typer.Option(
        Path("~/.local/share/iints-worker"), "--workspace", "-w", help="Persistent SQLite & job artifact workspace."
    ),
    host: str = typer.Option(
        "127.0.0.1", "--host", help="Bind address (keep 127.0.0.1 when accessed via SSH/Tailscale bridge)."
    ),
    port: int = typer.Option(8775, "--port"),
    node_id: str = typer.Option("jetson-orin-01", "--node-id"),
    token_path: Path = typer.Option(Path("~/.config/iints/worker.token"), "--token-path"),
    requeue_interrupted: bool = typer.Option(
        False, "--requeue-interrupted", help="Automatically re-queue running jobs interrupted by OS reboot."
    ),
) -> None:
    """Run the authenticated IINTS Remote Research Worker daemon (`systemd` entrypoint)."""
    import uvicorn

    app_instance = create_compute_worker_app(
        workspace.expanduser(),
        token_path=token_path.expanduser(),
        node_id=node_id,
        requeue_on_startup=requeue_interrupted,
    )
    console.print(
        f"[bold cyan]Starting IINTS Compute Worker ({node_id}) on http://{host}:{port} "
        f"| workspace={workspace.expanduser().resolve()}[/bold cyan]"
    )
    uvicorn.run(app_instance, host=host, port=port, log_level="info")


@experiment_app.command("template")
def cmd_experiment_template(
    out: Path = typer.Option(Path("experiment.yaml"), "--out", "-o", help="Output experiment YAML path."),
    job_type: PermittedJobType = typer.Option("forecasting_study", "--job-type"),
    name: str = typer.Option("jetson_synthetic_forecasting_v1", "--name"),
) -> None:
    """Write a schema-validated synthetic remote experiment YAML template."""
    spec = RemoteExperimentSpec(experiment_name=name, job_type=job_type)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dump_remote_experiment_yaml(spec), encoding="utf-8")
    console.print(f"[bold green]Wrote experiment template:[/bold green] {out.resolve()}")


@experiment_app.command("submit")
def cmd_experiment_submit(
    experiment_yaml: Path = typer.Argument(..., help="Path to declarative experiment YAML."),
    target: Optional[str] = typer.Option(None, "--target", "-t", help="Compute node ID (e.g. jetson-orin-01)."),
    wait: bool = typer.Option(False, "--wait", help="Poll until job completes (omit to disconnect immediately)."),
    poll_seconds: float = typer.Option(2.0, "--poll-seconds"),
    as_json: bool = typer.Option(False, "--json"),
    registry_file: Optional[Path] = typer.Option(None, "--registry-file"),
) -> None:
    """Submit an authenticated, schema-validated experiment to a compute node."""
    try:
        client = resolve_compute_client(target, registry_path=registry_file)
        rec = client.submit(experiment_yaml)
    except Exception as exc:
        console.print(f"[bold red]Submission rejected:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if wait:
        while rec.status in ("queued", "running"):
            time.sleep(max(0.5, poll_seconds))
            rec = client.status(rec.job_id)

    if as_json:
        console.print_json(data=rec.model_dump(mode="json"))
        return

    console.print(
        Panel(
            f"[bold]Job ID:[/bold] {rec.job_id}\n"
            f"[bold]Node:[/bold] {rec.node_id}\n"
            f"[bold]Experiment:[/bold] {rec.experiment_name} ({rec.job_type})\n"
            f"[bold]Status:[/bold] {rec.status} ({rec.progress_pct:.1f}% — {rec.progress_message})\n"
            f"[bold]Immutable Spec SHA-256:[/bold] {rec.spec_sha256}",
            title="IINTS Remote Experiment Submitted",
            border_style="green",
        )
    )


@experiment_app.command("list")
def cmd_experiment_list(
    target: Optional[str] = typer.Option(None, "--target", "-t"),
    status: Optional[str] = typer.Option(None, "--status"),
    limit: int = typer.Option(25, "--limit"),
    registry_file: Optional[Path] = typer.Option(None, "--registry-file"),
) -> None:
    """List recent jobs on the target compute node."""
    try:
        client = resolve_compute_client(target, registry_path=registry_file)
        jobs = client.list_jobs(limit=limit, status=status)
    except Exception as exc:
        console.print(f"[bold red]Failed to list jobs:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title=f"Remote Jobs on {client.node.node_id}")
    table.add_column("Job ID", style="cyan")
    table.add_column("Experiment")
    table.add_column("Type")
    table.add_column("Status")
    table.add_column("Progress", justify="right")
    table.add_column("Submitted UTC")
    for j in jobs:
        table.add_row(
            j.job_id,
            j.experiment_name,
            j.job_type,
            j.status,
            f"{j.progress_pct:.0f}%",
            j.submitted_utc,
        )
    console.print(table)


@experiment_app.command("status")
def cmd_experiment_status(
    job_id: str = typer.Argument(..., help="Job ID returned by `iints experiment submit`."),
    target: Optional[str] = typer.Option(None, "--target", "-t"),
    as_json: bool = typer.Option(False, "--json"),
    registry_file: Optional[Path] = typer.Option(None, "--registry-file"),
) -> None:
    """Query live status, progress, exit code, and recorded hardware/metrics summary for `JOB_ID`."""
    try:
        client = resolve_compute_client(target, registry_path=registry_file)
        rec = client.status(job_id)
    except ComputeClientError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if as_json:
        console.print_json(data=rec.model_dump(mode="json"))
        return

    console.print(
        Panel(
            f"[bold]Job ID:[/bold] {rec.job_id}\n"
            f"[bold]Node:[/bold] {rec.node_id} | [bold]Type:[/bold] {rec.job_type}\n"
            f"[bold]Status:[/bold] {rec.status} | [bold]Progress:[/bold] {rec.progress_pct:.1f}% ({rec.progress_message})\n"
            f"[bold]Submitted:[/bold] {rec.submitted_utc} | [bold]Started:[/bold] {rec.started_utc or '—'} | [bold]Finished:[/bold] {rec.finished_utc or '—'}\n"
            f"[bold]Exit Code:[/bold] {rec.exit_code if rec.exit_code is not None else '—'} | [bold]Artifacts:[/bold] {rec.artifact_count}\n"
            f"[bold]Manifest SHA-256:[/bold] {rec.artifact_manifest_sha256 or '—'}"
            + (f"\n[bold red]Error:[/bold red] {rec.error_summary}" if rec.error_summary else "")
            + (f"\n[bold yellow]Recovery:[/bold yellow] {rec.recovery_notes}" if rec.recovery_notes else ""),
            title=f"Experiment Status — {rec.experiment_name}",
        )
    )
    if rec.metrics_summary:
        console.print("[bold]Metrics Summary:[/bold]")
        console.print(json.dumps(rec.metrics_summary, indent=2))


@experiment_app.command("logs")
def cmd_experiment_logs(
    job_id: str = typer.Argument(..., help="Job ID."),
    target: Optional[str] = typer.Option(None, "--target", "-t"),
    tail_bytes: int = typer.Option(65536, "--tail-bytes"),
    registry_file: Optional[Path] = typer.Option(None, "--registry-file"),
) -> None:
    """Retrieve captured `stdout` and `stderr` logs for `JOB_ID`."""
    try:
        client = resolve_compute_client(target, registry_path=registry_file)
        data = client.logs(job_id, tail_bytes=tail_bytes)
    except Exception as exc:
        console.print(f"[bold red]Failed to fetch logs:[/bold red] {exc}")
        raise typer.Exit(code=1)

    console.print(f"[bold cyan]=== STDOUT ({job_id}, status={data.get('status')}) ===[/bold cyan]")
    console.print(data.get("stdout") or "[dim](empty)[/dim]")
    if data.get("stderr"):
        console.print(f"[bold yellow]=== STDERR ({job_id}) ===[/bold yellow]")
        console.print(data["stderr"])


@experiment_app.command("artifacts")
def cmd_experiment_artifacts(
    job_id: str = typer.Argument(..., help="Job ID."),
    target: Optional[str] = typer.Option(None, "--target", "-t"),
    download_dir: Optional[Path] = typer.Option(
        None, "--download-dir", "-d", help="Download and SHA-256-verify full job bundle into this directory."
    ),
    registry_file: Optional[Path] = typer.Option(None, "--registry-file"),
) -> None:
    """List SHA-256-indexed artifacts for `JOB_ID` and optionally download & verify them locally."""
    try:
        client = resolve_compute_client(target, registry_path=registry_file)
        res = client.artifacts(job_id, download_dir=download_dir)
    except Exception as exc:
        console.print(f"[bold red]Failed to retrieve artifacts:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title=f"Artifacts — {job_id} (Manifest SHA-256: {str(res.get('artifact_manifest_sha256') or '—')[:16]}...)")
    table.add_column("Relative Path", style="cyan")
    table.add_column("Bytes", justify="right")
    table.add_column("SHA-256")
    for a in res.get("artifacts", []):
        table.add_row(a["relative_path"], str(a["size_bytes"]), a["sha256"])
    console.print(table)

    if download_dir is not None:
        integ = res.get("integrity", {})
        console.print(
            f"[bold green]Downloaded {res.get('extracted_count')} files to:[/bold green] {res.get('downloaded_to')} "
            f"| SHA-256 verified={integ.get('verified')} ({integ.get('checked_files')} tracked artifacts)"
        )


@experiment_app.command("cancel")
def cmd_experiment_cancel(
    job_id: str = typer.Argument(..., help="Job ID to cancel."),
    target: Optional[str] = typer.Option(None, "--target", "-t"),
    registry_file: Optional[Path] = typer.Option(None, "--registry-file"),
) -> None:
    """Cancel a queued or running job on the target compute node."""
    try:
        client = resolve_compute_client(target, registry_path=registry_file)
        rec = client.cancel(job_id)
    except Exception as exc:
        console.print(f"[bold red]Cancel failed:[/bold red] {exc}")
        raise typer.Exit(code=1)
    console.print(f"[bold yellow]Job {rec.job_id} status -> {rec.status}[/bold yellow] ({rec.progress_message})")
