use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

static WORKFLOW_JOBS: OnceLock<Mutex<HashMap<String, WorkflowJobRecord>>> = OnceLock::new();
static NEXT_WORKFLOW_JOB_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
struct WorkflowJobRecord {
    status: String,
    phase: String,
    progress_percent: f64,
    message: String,
    cancel_requested: bool,
    result: Option<Value>,
    error: Option<String>,
    started: Instant,
    progress_path: PathBuf,
    cancel_path: PathBuf,
}

fn workflow_jobs() -> &'static Mutex<HashMap<String, WorkflowJobRecord>> {
    WORKFLOW_JOBS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn workflow_job_payload(job_id: &str, record: &WorkflowJobRecord) -> Value {
    json!({
        "job_id": job_id,
        "status": record.status,
        "phase": record.phase,
        "progress_percent": record.progress_percent,
        "message": record.message,
        "cancel_requested": record.cancel_requested,
        "elapsed_seconds": record.started.elapsed().as_secs_f64(),
        "result": record.result,
        "error": record.error,
    })
}

#[derive(Debug, Clone)]
struct PythonCandidate {
    program: String,
    prefix_args: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MechanisticRunRequest {
    model: String,
    output_dir: String,
    start: Option<f64>,
    end: Option<f64>,
    points: Option<i64>,
    variables: Option<Vec<String>>,
    source_url: Option<String>,
    model_license: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CopasiRunRequest {
    model: String,
    output_dir: String,
    task: Option<String>,
    timeout_seconds: Option<i64>,
    allow_external_execution: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CellmlValidationRequest {
    model: String,
    output_dir: String,
    timeout_seconds: Option<i64>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FmiRunRequest {
    model: String,
    output_dir: String,
    start: Option<f64>,
    end: Option<f64>,
    output_interval: Option<f64>,
    variables: Option<Vec<String>>,
    timeout_seconds: Option<i64>,
    trust_native_code: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BindingQueryRequest {
    uniprot: String,
    output_dir: String,
    cutoff_nm: Option<i64>,
    max_records: Option<i64>,
    timeout_seconds: Option<i64>,
}

fn python_candidates() -> Vec<PythonCandidate> {
    let mut candidates = Vec::new();
    if let Ok(value) = env::var("IINTS_PYTHON") {
        if !value.trim().is_empty() {
            candidates.push(PythonCandidate {
                program: value,
                prefix_args: Vec::new(),
            });
        }
    }
    if let Some(path) = managed_python_engine_path() {
        if path.is_file() {
            candidates.push(PythonCandidate {
                program: path.to_string_lossy().into_owned(),
                prefix_args: Vec::new(),
            });
        }
    }
    if cfg!(windows) {
        candidates.push(PythonCandidate {
            program: "py".to_string(),
            prefix_args: vec!["-3".to_string()],
        });
        candidates.push(PythonCandidate {
            program: "python".to_string(),
            prefix_args: Vec::new(),
        });
    } else {
        if cfg!(target_os = "macos") {
            for path in [
                "/opt/homebrew/bin/python3",
                "/usr/local/bin/python3",
                "/opt/local/bin/python3",
                "/Library/Frameworks/Python.framework/Versions/Current/bin/python3",
                "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3",
                "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3",
                "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3",
                "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3",
                "/Library/Frameworks/Python.framework/Versions/3.10/bin/python3",
            ] {
                if Path::new(path).is_file() {
                    candidates.push(PythonCandidate {
                        program: path.to_string(),
                        prefix_args: Vec::new(),
                    });
                }
            }
        }
        candidates.push(PythonCandidate {
            program: "python3".to_string(),
            prefix_args: Vec::new(),
        });
        candidates.push(PythonCandidate {
            program: "python".to_string(),
            prefix_args: Vec::new(),
        });
    }
    candidates
}

fn bridge_working_dir() -> Option<PathBuf> {
    let home = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
    let path = PathBuf::from(home);
    path.is_dir().then_some(path)
}

fn python_bridge_timeout(args: &[String]) -> Duration {
    let command = args.first().map(String::as_str).unwrap_or_default();
    let seconds = match command {
        "compute-desktop" => 300,
        "status"
        | "workflows"
        | "diagnostics"
        | "update-info"
        | "molecules"
        | "evidence-connectors"
        | "mechanistic-status"
        | "cross-scale-status"
        | "forecasting-status"
        | "history"
        | "ai-check"
        | "ai-models" => 20,
        "forecasting-predict-window" => 30,
        "preview" | "mechanistic-inspect" | "copasi-inspect" | "cellml-inspect" | "fmi-inspect" => {
            60
        }
        "molecule-pae"
        | "binding-query"
        | "cellml-validate"
        | "mdmp-certify"
        | "academic-bundle"
        | "medgemma-explain"
        | "forecasting-edge-benchmark" => 300,
        "forecasting-run-baselines" => 600,
        "genomics-sim" | "tissue-stress" | "mechanistic-run" | "copasi-run" | "fmi-run" => 900,
        "ai-start" | "ai-ask" => 1_200,
        "run" | "forecasting-train-study" => 1_800,
        _ => 120,
    };
    Duration::from_secs(seconds)
}

fn collect_pipe<T>(mut pipe: T) -> Result<Vec<u8>, String>
where
    T: Read,
{
    let mut bytes = Vec::new();
    pipe.read_to_end(&mut bytes)
        .map_err(|error| format!("Could not read Python bridge output: {error}"))?;
    Ok(bytes)
}

fn join_pipe_reader(
    handle: thread::JoinHandle<Result<Vec<u8>, String>>,
) -> Result<Vec<u8>, String> {
    handle
        .join()
        .map_err(|_| "Python bridge output reader stopped unexpectedly.".to_string())?
}

fn command_output_with_timeout(
    mut command: Command,
    timeout: Duration,
    label: &str,
) -> Result<Output, String> {
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|error| format!("Could not start {label}: {error}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("Could not capture stdout from {label}."))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| format!("Could not capture stderr from {label}."))?;
    let stdout_reader = thread::spawn(move || collect_pipe(stdout));
    let stderr_reader = thread::spawn(move || collect_pipe(stderr));
    let deadline = Instant::now() + timeout;

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(50)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = join_pipe_reader(stdout_reader);
                let _ = join_pipe_reader(stderr_reader);
                return Err(format!(
                    "{label} timed out after {} seconds and was stopped.",
                    timeout.as_secs()
                ));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = join_pipe_reader(stdout_reader);
                let _ = join_pipe_reader(stderr_reader);
                return Err(format!("Could not monitor {label}: {error}"));
            }
        }
    };

    Ok(Output {
        status,
        stdout: join_pipe_reader(stdout_reader)?,
        stderr: join_pipe_reader(stderr_reader)?,
    })
}

fn run_python_bridge(args: &[String]) -> Result<Value, String> {
    let mut attempts = Vec::new();
    let timeout = python_bridge_timeout(args);
    for candidate in python_candidates() {
        let mut command = Command::new(&candidate.program);
        command.args(&candidate.prefix_args);
        command.args(["-m", "iints_desktop.tauri_bridge"]);
        command.args(args);
        command.env("PYTHONUTF8", "1");
        command.env("PYTHONSAFEPATH", "1");
        if let Some(working_dir) = bridge_working_dir() {
            // Avoid importing relative to an app bundle, mounted DMG, or removable
            // research volume. Installed packages remain available via site-packages.
            command.current_dir(working_dir);
        }

        let label = format!("Python bridge via {}", candidate.program);
        match command_output_with_timeout(command, timeout, &label) {
            Ok(output) => {
                let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                if !output.status.success() && stdout.is_empty() {
                    attempts.push(format!(
                        "{} {:?}: exit {}; {}",
                        candidate.program, candidate.prefix_args, output.status, stderr
                    ));
                    continue;
                }
                let envelope: Value = serde_json::from_str(&stdout).map_err(|error| {
                    format!(
                        "Python bridge returned invalid JSON via {}: {error}. stdout={stdout:?} stderr={stderr:?}",
                        candidate.program
                    )
                })?;
                if envelope.get("ok").and_then(Value::as_bool) == Some(true) {
                    return Ok(envelope.get("data").cloned().unwrap_or_else(|| json!({})));
                }
                let message = envelope
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("Python bridge reported an error");
                let details = envelope
                    .get("details")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if !details.is_empty() {
                    eprintln!("IINTS Python bridge diagnostic:\n{details}");
                }
                return Err(message.to_string());
            }
            Err(error) => {
                if error.contains("timed out after") {
                    return Err(format!(
                        "The IINTS Python research engine did not respond in time. Open Settings and run 'Refresh versions'. If this repeats, use 'Install or update Python SDK' to repair the private engine.\n{error}"
                    ));
                }
                attempts.push(format!(
                    "{} {:?}: {error}",
                    candidate.program, candidate.prefix_args
                ));
            }
        }
    }
    Err(format!(
        "The IINTS Python research engine is not installed or could not be found. Open Settings and choose 'Install or update Python SDK'. The app will create a private engine under ~/.iints-af when Python 3.11-3.14 is available. Advanced users may instead set IINTS_PYTHON.\nAttempts:\n{}",
        attempts.join("\n")
    ))
}

async fn run_python_bridge_async(args: Vec<String>) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || run_python_bridge(&args))
        .await
        .map_err(|error| format!("Python bridge task failed: {error}"))?
}

#[tauri::command]
async fn desktop_status() -> Result<Value, String> {
    run_python_bridge_async(vec!["status".to_string()]).await
}

#[tauri::command]
fn desktop_app_info() -> Value {
    json!({
        "app_version": env!("CARGO_PKG_VERSION"),
        "product_name": "IINTS-AF Research Workbench",
        "platform": env::consts::OS,
        "architecture": env::consts::ARCH,
        "release_url": "https://github.com/python35/IINTS-SDK/releases/tag/tauri-beta-latest",
        "guide_url": "https://python35.github.io/IINTS-SDK/RESEARCH_WORKBENCH_GUIDE/"
    })
}

#[tauri::command]
async fn list_workflows() -> Result<Value, String> {
    run_python_bridge_async(vec!["workflows".to_string()]).await
}

#[tauri::command]
async fn desktop_diagnostics() -> Result<Value, String> {
    run_python_bridge_async(vec!["diagnostics".to_string()]).await
}

#[tauri::command]
async fn desktop_update_info(refresh: Option<bool>) -> Result<Value, String> {
    let mut args = vec![
        "update-info".to_string(),
        "--app-version".to_string(),
        env!("CARGO_PKG_VERSION").to_string(),
    ];
    if refresh.unwrap_or(false) {
        args.push("--refresh".to_string());
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn list_molecule_assets(output_dir: Option<String>) -> Result<Value, String> {
    let mut args = vec!["molecules".to_string()];
    if let Some(output) = output_dir {
        if !output.trim().is_empty() {
            args.push("--output-dir".to_string());
            args.push(output);
        }
    }
    run_python_bridge_async(args).await
}

fn is_allowed_molecule_target(target: &str) -> bool {
    matches!(
        target,
        "insulin-mutation" | "glucagon" | "glut4" | "insulin-receptor" | "glucagon-receptor"
    )
}

#[tauri::command]
async fn generate_molecule_pae(target: String, output_dir: String) -> Result<Value, String> {
    if !is_allowed_molecule_target(target.trim()) {
        return Err("Unsupported AlphaFold PAE target.".to_string());
    }
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    run_python_bridge_async(vec![
        "molecule-pae".to_string(),
        "--target".to_string(),
        target,
        "--output-dir".to_string(),
        output_dir,
    ])
    .await
}

#[tauri::command]
async fn list_evidence_connectors() -> Result<Value, String> {
    run_python_bridge_async(vec!["evidence-connectors".to_string()]).await
}

#[tauri::command]
async fn run_genomics_simulation(
    gene: String,
    variant: String,
    output_dir: String,
    duration_minutes: Option<i64>,
) -> Result<Value, String> {
    if variant.trim().is_empty() {
        return Err("variant is required".to_string());
    }
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    let duration = duration_minutes.unwrap_or(360).clamp(60, 24 * 60);
    run_python_bridge_async(vec![
        "genomics-sim".to_string(),
        "--gene".to_string(),
        if gene.trim().is_empty() {
            "INSR".to_string()
        } else {
            gene
        },
        "--variant".to_string(),
        variant,
        "--output-dir".to_string(),
        output_dir,
        "--duration-minutes".to_string(),
        duration.to_string(),
    ])
    .await
}

#[tauri::command]
async fn run_tissue_stress(
    muscle_percent: Option<f64>,
    liver_percent: Option<f64>,
    output_dir: String,
) -> Result<Value, String> {
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    let muscle = muscle_percent.unwrap_or(30.0).clamp(0.0, 100.0);
    let liver = liver_percent.unwrap_or(100.0).clamp(0.0, 100.0);
    run_python_bridge_async(vec![
        "tissue-stress".to_string(),
        "--muscle-percent".to_string(),
        muscle.to_string(),
        "--liver-percent".to_string(),
        liver.to_string(),
        "--output-dir".to_string(),
        output_dir,
    ])
    .await
}

#[tauri::command]
async fn mechanistic_engine_status() -> Result<Value, String> {
    run_python_bridge_async(vec!["mechanistic-status".to_string()]).await
}

#[tauri::command]
async fn inspect_mechanistic_model(model: String) -> Result<Value, String> {
    if model.trim().is_empty() {
        return Err("model path is required".to_string());
    }
    run_python_bridge_async(vec![
        "mechanistic-inspect".to_string(),
        "--model".to_string(),
        model,
    ])
    .await
}

#[tauri::command]
async fn run_mechanistic_model(request: MechanisticRunRequest) -> Result<Value, String> {
    let MechanisticRunRequest {
        model,
        output_dir,
        start,
        end,
        points,
        variables,
        source_url,
        model_license,
    } = request;
    if model.trim().is_empty() {
        return Err("model path is required".to_string());
    }
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    let start_value = start.unwrap_or(0.0);
    let end_value = end.unwrap_or(1440.0);
    if !start_value.is_finite() || !end_value.is_finite() || end_value <= start_value {
        return Err("end must be finite and greater than start".to_string());
    }
    let bounded_points = points.unwrap_or(289);
    if !(2..=1_000_001).contains(&bounded_points) {
        return Err("points must be between 2 and 1,000,001".to_string());
    }
    let mut args = vec![
        "mechanistic-run".to_string(),
        "--model".to_string(),
        model,
        "--output-dir".to_string(),
        output_dir,
        "--start".to_string(),
        start_value.to_string(),
        "--end".to_string(),
        end_value.to_string(),
        "--points".to_string(),
        bounded_points.to_string(),
    ];
    let requested_variables = variables.unwrap_or_default();
    if requested_variables.len() > 256 {
        return Err("at most 256 variables may be selected".to_string());
    }
    for variable in requested_variables {
        if !variable.trim().is_empty() {
            args.push("--variable".to_string());
            args.push(variable);
        }
    }
    for (flag, value) in [
        ("--source-url", source_url),
        ("--model-license", model_license),
    ] {
        if let Some(text) = value {
            if !text.trim().is_empty() {
                args.push(flag.to_string());
                args.push(text);
            }
        }
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn cross_scale_engine_status() -> Result<Value, String> {
    run_python_bridge_async(vec!["cross-scale-status".to_string()]).await
}

#[tauri::command]
async fn inspect_copasi_model(model: String) -> Result<Value, String> {
    if model.trim().is_empty() {
        return Err("COPASI model path is required".to_string());
    }
    run_python_bridge_async(vec![
        "copasi-inspect".to_string(),
        "--model".to_string(),
        model,
    ])
    .await
}

#[tauri::command]
async fn run_copasi_analysis(request: CopasiRunRequest) -> Result<Value, String> {
    if request.model.trim().is_empty() || request.output_dir.trim().is_empty() {
        return Err("COPASI model and output directory are required".to_string());
    }
    if request.allow_external_execution != Some(true) {
        return Err(
            "Review the COPASI tasks and explicitly allow external execution first".to_string(),
        );
    }
    let timeout = request.timeout_seconds.unwrap_or(900);
    if !(1..=86_400).contains(&timeout) {
        return Err("COPASI timeout must be between 1 and 86,400 seconds".to_string());
    }
    let mut args = vec![
        "copasi-run".to_string(),
        "--model".to_string(),
        request.model,
        "--output-dir".to_string(),
        request.output_dir,
        "--timeout-seconds".to_string(),
        timeout.to_string(),
        "--allow-external-execution".to_string(),
    ];
    if let Some(task) = request.task {
        if !task.trim().is_empty() {
            args.push("--task".to_string());
            args.push(task);
        }
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn inspect_cellml_reference(model: String) -> Result<Value, String> {
    if model.trim().is_empty() {
        return Err("CellML model path is required".to_string());
    }
    run_python_bridge_async(vec![
        "cellml-inspect".to_string(),
        "--model".to_string(),
        model,
    ])
    .await
}

#[tauri::command]
async fn validate_cellml_reference(request: CellmlValidationRequest) -> Result<Value, String> {
    if request.model.trim().is_empty() || request.output_dir.trim().is_empty() {
        return Err("CellML model and output directory are required".to_string());
    }
    let timeout = request.timeout_seconds.unwrap_or(120);
    if !(1..=86_400).contains(&timeout) {
        return Err("OpenCOR timeout must be between 1 and 86,400 seconds".to_string());
    }
    run_python_bridge_async(vec![
        "cellml-validate".to_string(),
        "--model".to_string(),
        request.model,
        "--output-dir".to_string(),
        request.output_dir,
        "--timeout-seconds".to_string(),
        timeout.to_string(),
    ])
    .await
}

#[tauri::command]
async fn inspect_fmu_model(model: String) -> Result<Value, String> {
    if model.trim().is_empty() {
        return Err("FMU path is required".to_string());
    }
    run_python_bridge_async(vec![
        "fmi-inspect".to_string(),
        "--model".to_string(),
        model,
    ])
    .await
}

#[tauri::command]
async fn run_fmi_model(request: FmiRunRequest) -> Result<Value, String> {
    if request.model.trim().is_empty() || request.output_dir.trim().is_empty() {
        return Err("FMU and output directory are required".to_string());
    }
    if request.trust_native_code != Some(true) {
        return Err(
            "Review the FMU publisher/hash and explicitly trust native code first".to_string(),
        );
    }
    let start = request.start.unwrap_or(0.0);
    let end = request.end.unwrap_or(60.0);
    let interval = request.output_interval.unwrap_or(0.1);
    if !start.is_finite()
        || !end.is_finite()
        || !interval.is_finite()
        || end <= start
        || interval <= 0.0
    {
        return Err(
            "FMI timing values must be finite, with end > start and interval > 0".to_string(),
        );
    }
    if (end - start) / interval > 1_000_000.0 {
        return Err("FMI run exceeds the 1,000,001-row safety limit".to_string());
    }
    let timeout = request.timeout_seconds.unwrap_or(300);
    if !(1..=86_400).contains(&timeout) {
        return Err("FMI timeout must be between 1 and 86,400 seconds".to_string());
    }
    let mut args = vec![
        "fmi-run".to_string(),
        "--model".to_string(),
        request.model,
        "--output-dir".to_string(),
        request.output_dir,
        "--start".to_string(),
        start.to_string(),
        "--end".to_string(),
        end.to_string(),
        "--output-interval".to_string(),
        interval.to_string(),
        "--timeout-seconds".to_string(),
        timeout.to_string(),
        "--trust-native-code".to_string(),
    ];
    let variables = request.variables.unwrap_or_default();
    if variables.len() > 256 {
        return Err("At most 256 FMU variables may be selected".to_string());
    }
    for variable in variables {
        if !variable.trim().is_empty() {
            args.push("--variable".to_string());
            args.push(variable);
        }
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn query_bindingdb_evidence(request: BindingQueryRequest) -> Result<Value, String> {
    if request.uniprot.trim().is_empty() || request.output_dir.trim().is_empty() {
        return Err("UniProt accession and output directory are required".to_string());
    }
    let cutoff = request.cutoff_nm.unwrap_or(10_000);
    if !(1..=1_000_000_000).contains(&cutoff) {
        return Err("BindingDB cutoff must be between 1 and 1,000,000,000 nM".to_string());
    }
    let max_records = request.max_records.unwrap_or(5_000);
    if !(1..=100_000).contains(&max_records) {
        return Err("BindingDB max records must be between 1 and 100,000".to_string());
    }
    let timeout = request.timeout_seconds.unwrap_or(30);
    if !(1..=300).contains(&timeout) {
        return Err("BindingDB timeout must be between 1 and 300 seconds".to_string());
    }
    run_python_bridge_async(vec![
        "binding-query".to_string(),
        "--uniprot".to_string(),
        request.uniprot,
        "--output-dir".to_string(),
        request.output_dir,
        "--cutoff-nm".to_string(),
        cutoff.to_string(),
        "--max-records".to_string(),
        max_records.to_string(),
        "--timeout-seconds".to_string(),
        timeout.to_string(),
    ])
    .await
}

#[tauri::command]
async fn run_workflow(
    workflow_key: String,
    output_dir: String,
    seed: i64,
) -> Result<Value, String> {
    if workflow_key.trim().is_empty() {
        return Err("workflow_key is required".to_string());
    }
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    run_python_bridge_async(vec![
        "run".to_string(),
        "--workflow-key".to_string(),
        workflow_key,
        "--output-dir".to_string(),
        output_dir,
        "--seed".to_string(),
        seed.to_string(),
    ])
    .await
}

#[tauri::command]
fn start_workflow_job(
    workflow_key: String,
    output_dir: String,
    seed: i64,
    auto_prepare: Option<bool>,
    ai_review: Option<bool>,
    ai_model: Option<String>,
    ai_host: Option<String>,
) -> Result<Value, String> {
    if workflow_key.trim().is_empty() {
        return Err("workflow_key is required".to_string());
    }
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    if !(0..=i32::MAX as i64).contains(&seed) {
        return Err("seed must be between 0 and 2147483647".to_string());
    }

    let sequence = NEXT_WORKFLOW_JOB_ID.fetch_add(1, Ordering::Relaxed);
    let job_id = format!("workflow-{}-{sequence}", std::process::id());
    let job_dir = env::temp_dir().join("iints-af-workflow-jobs").join(&job_id);
    fs::create_dir_all(&job_dir)
        .map_err(|error| format!("Could not create workflow job directory: {error}"))?;
    let progress_path = job_dir.join("progress.json");
    let cancel_path = job_dir.join("cancel.requested");

    {
        let mut jobs = workflow_jobs()
            .lock()
            .map_err(|_| "Workflow job registry is unavailable".to_string())?;
        if jobs
            .values()
            .any(|job| matches!(job.status.as_str(), "queued" | "running" | "cancelling"))
        {
            return Err(
                "A protocol is already running. Finish or cancel it before starting another."
                    .to_string(),
            );
        }
        if jobs.len() >= 64 {
            if let Some(stale_id) = jobs
                .iter()
                .find(|(_, job)| {
                    matches!(job.status.as_str(), "completed" | "failed" | "cancelled")
                })
                .map(|(id, _)| id.clone())
            {
                if let Some(stale) = jobs.remove(&stale_id) {
                    let _ =
                        fs::remove_dir_all(stale.progress_path.parent().unwrap_or(Path::new("")));
                }
            }
        }
        jobs.insert(
            job_id.clone(),
            WorkflowJobRecord {
                status: "queued".to_string(),
                phase: "queued".to_string(),
                progress_percent: 0.0,
                message: "Workflow queued".to_string(),
                cancel_requested: false,
                result: None,
                error: None,
                started: Instant::now(),
                progress_path: progress_path.clone(),
                cancel_path: cancel_path.clone(),
            },
        );
    }

    let thread_job_id = job_id.clone();
    thread::spawn(move || {
        if let Ok(mut jobs) = workflow_jobs().lock() {
            if let Some(job) = jobs.get_mut(&thread_job_id) {
                job.status = "running".to_string();
                job.phase = "preparing".to_string();
                job.message = "Starting Python research engine".to_string();
            }
        }
        let mut args = vec![
            "run".to_string(),
            "--workflow-key".to_string(),
            workflow_key,
            "--output-dir".to_string(),
            output_dir,
            "--seed".to_string(),
            seed.to_string(),
            "--progress-file".to_string(),
            progress_path.to_string_lossy().into_owned(),
            "--cancel-file".to_string(),
            cancel_path.to_string_lossy().into_owned(),
        ];
        if auto_prepare == Some(false) {
            args.push("--no-auto-prepare".to_string());
        }
        if ai_review == Some(true) {
            args.push("--ai-review".to_string());
            args.extend([
                "--ai-model".to_string(),
                ai_model.unwrap_or_else(|| "ministral-3:8b".to_string()),
            ]);
            args.extend([
                "--ai-host".to_string(),
                ai_host.unwrap_or_else(|| "http://127.0.0.1:11434".to_string()),
            ]);
        }
        let result = run_python_bridge(&args);
        if let Ok(mut jobs) = workflow_jobs().lock() {
            if let Some(job) = jobs.get_mut(&thread_job_id) {
                match result {
                    Ok(value) => {
                        job.status = "completed".to_string();
                        job.phase = "complete".to_string();
                        job.progress_percent = 100.0;
                        job.message = "Workflow and artifacts completed".to_string();
                        job.result = Some(value);
                    }
                    Err(error)
                        if job.cancel_requested || error.to_lowercase().contains("cancel") =>
                    {
                        job.status = "cancelled".to_string();
                        job.phase = "cancelled".to_string();
                        job.message = "Workflow cancelled; partial artifacts may remain for audit"
                            .to_string();
                        job.error = Some(error);
                    }
                    Err(error) => {
                        job.status = "failed".to_string();
                        job.phase = "failed".to_string();
                        job.message = "Workflow failed".to_string();
                        job.error = Some(error);
                    }
                }
            }
        }
    });

    Ok(json!({"job_id": job_id, "status": "queued"}))
}

#[tauri::command]
fn workflow_job_status(job_id: String) -> Result<Value, String> {
    if job_id.trim().is_empty() {
        return Err("job_id is required".to_string());
    }
    let progress_path = {
        let jobs = workflow_jobs()
            .lock()
            .map_err(|_| "Workflow job registry is unavailable".to_string())?;
        jobs.get(&job_id)
            .map(|job| job.progress_path.clone())
            .ok_or_else(|| "Unknown workflow job".to_string())?
    };

    let progress = fs::read_to_string(&progress_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
    let mut jobs = workflow_jobs()
        .lock()
        .map_err(|_| "Workflow job registry is unavailable".to_string())?;
    let job = jobs
        .get_mut(&job_id)
        .ok_or_else(|| "Unknown workflow job".to_string())?;
    if matches!(job.status.as_str(), "queued" | "running" | "cancelling") {
        if let Some(progress) = progress {
            if let Some(phase) = progress.get("phase").and_then(Value::as_str) {
                job.phase = phase.to_string();
            }
            if let Some(percent) = progress.get("progress_percent").and_then(Value::as_f64) {
                job.progress_percent = percent.clamp(0.0, 100.0);
            }
            if let Some(message) = progress.get("message").and_then(Value::as_str) {
                job.message = message.to_string();
            }
        }
    }
    Ok(workflow_job_payload(&job_id, job))
}

#[tauri::command]
fn cancel_workflow_job(job_id: String) -> Result<Value, String> {
    let mut jobs = workflow_jobs()
        .lock()
        .map_err(|_| "Workflow job registry is unavailable".to_string())?;
    let job = jobs
        .get_mut(&job_id)
        .ok_or_else(|| "Unknown workflow job".to_string())?;
    if matches!(job.status.as_str(), "completed" | "failed" | "cancelled") {
        return Ok(workflow_job_payload(&job_id, job));
    }
    fs::write(&job.cancel_path, b"cancel\n")
        .map_err(|error| format!("Could not request workflow cancellation: {error}"))?;
    job.cancel_requested = true;
    job.status = "cancelling".to_string();
    job.phase = "cancelling".to_string();
    job.message = "Cancellation requested; waiting for a safe simulation boundary".to_string();
    Ok(workflow_job_payload(&job_id, job))
}

#[tauri::command]
async fn preview_results(csv: String, max_rows: Option<i64>) -> Result<Value, String> {
    if csv.trim().is_empty() {
        return Err("csv path is required".to_string());
    }
    let bounded_rows = max_rows.unwrap_or(80).clamp(1, 200);
    run_python_bridge_async(vec![
        "preview".to_string(),
        "--csv".to_string(),
        csv,
        "--max-rows".to_string(),
        bounded_rows.to_string(),
    ])
    .await
}

#[tauri::command]
async fn compartment_timeline(csv: String, max_points: Option<i64>) -> Result<Value, String> {
    if csv.trim().is_empty() {
        return Err("csv path is required".to_string());
    }
    let bounded_points = max_points.unwrap_or(400).clamp(2, 2000);
    run_python_bridge_async(vec![
        "compartments".to_string(),
        "--csv".to_string(),
        csv,
        "--max-points".to_string(),
        bounded_points.to_string(),
    ])
    .await
}

#[tauri::command]
async fn run_history(output_dir: String, limit: Option<i64>) -> Result<Value, String> {
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    let bounded_limit = limit.unwrap_or(25).clamp(1, 200);
    run_python_bridge_async(vec![
        "history".to_string(),
        "--output-dir".to_string(),
        output_dir,
        "--limit".to_string(),
        bounded_limit.to_string(),
    ])
    .await
}

#[tauri::command]
async fn certify_mdmp(
    csv: String,
    quick_rows: Option<i64>,
    full: Option<bool>,
) -> Result<Value, String> {
    if csv.trim().is_empty() {
        return Err("csv path is required".to_string());
    }
    let bounded_rows = quick_rows.unwrap_or(5000).clamp(10, 250_000);
    let mut args = vec![
        "mdmp-certify".to_string(),
        "--csv".to_string(),
        csv,
        "--quick-rows".to_string(),
        bounded_rows.to_string(),
    ];
    if full.unwrap_or(false) {
        args.push("--full".to_string());
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn export_academic_bundle(
    run_dir: String,
    title: Option<String>,
    description: Option<String>,
    creator: Option<String>,
    orcid: Option<String>,
    license_id: Option<String>,
    source_ids: Option<Vec<String>>,
) -> Result<Value, String> {
    if run_dir.trim().is_empty() {
        return Err("run_dir is required".to_string());
    }
    let mut args = vec![
        "academic-bundle".to_string(),
        "--run-dir".to_string(),
        run_dir,
    ];
    for (flag, value) in [
        ("--title", title),
        ("--description", description),
        ("--creator", creator),
        ("--orcid", orcid),
        ("--license", license_id),
    ] {
        if let Some(text) = value {
            if !text.trim().is_empty() {
                args.push(flag.to_string());
                args.push(text);
            }
        }
    }
    for source_id in source_ids.unwrap_or_default() {
        if !source_id.trim().is_empty() {
            args.push("--source-id".to_string());
            args.push(source_id);
        }
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn check_local_ai(model: String, host: Option<String>) -> Result<Value, String> {
    let mut args = vec![
        "ai-check".to_string(),
        "--model".to_string(),
        if model.trim().is_empty() {
            "ministral-3:8b".to_string()
        } else {
            model
        },
    ];
    if let Some(host_value) = host {
        if !host_value.trim().is_empty() {
            args.push("--host".to_string());
            args.push(host_value);
        }
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn list_local_ai_models(host: Option<String>) -> Result<Value, String> {
    let mut args = vec!["ai-models".to_string()];
    if let Some(host_value) = host {
        if !host_value.trim().is_empty() {
            args.push("--host".to_string());
            args.push(host_value);
        }
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn start_local_ai(
    model: String,
    host: Option<String>,
    no_pull: Option<bool>,
) -> Result<Value, String> {
    let mut args = vec![
        "ai-start".to_string(),
        "--model".to_string(),
        if model.trim().is_empty() {
            "ministral-3:8b".to_string()
        } else {
            model
        },
    ];
    if let Some(host_value) = host {
        if !host_value.trim().is_empty() {
            args.push("--host".to_string());
            args.push(host_value);
        }
    }
    if no_pull.unwrap_or(false) {
        args.push("--no-pull".to_string());
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn ask_local_ai(
    question: String,
    model: String,
    host: Option<String>,
    csv: Option<String>,
) -> Result<Value, String> {
    if question.trim().is_empty() {
        return Err("question is required".to_string());
    }
    let mut args = vec![
        "ai-ask".to_string(),
        "--question".to_string(),
        question,
        "--model".to_string(),
        if model.trim().is_empty() {
            "ministral-3:8b".to_string()
        } else {
            model
        },
    ];
    if let Some(host_value) = host {
        if !host_value.trim().is_empty() {
            args.push("--host".to_string());
            args.push(host_value);
        }
    }
    if let Some(csv_value) = csv {
        if !csv_value.trim().is_empty() {
            args.push("--csv".to_string());
            args.push(csv_value);
        }
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn explain_results_medgemma(
    csv: String,
    model: Option<String>,
    host: Option<String>,
    language: Option<String>,
    digest_only: Option<bool>,
    question: Option<String>,
) -> Result<Value, String> {
    if csv.trim().is_empty() {
        return Err("csv path is required".to_string());
    }
    let lang = match language.as_deref().map(str::trim) {
        Some(val) if val.eq_ignore_ascii_case("en") => "en",
        _ => "nl",
    };
    let mut args = vec![
        "medgemma-explain".to_string(),
        "--csv".to_string(),
        csv,
        "--language".to_string(),
        lang.to_string(),
    ];
    if let Some(model_value) = model.filter(|v| !v.trim().is_empty()) {
        args.push("--model".to_string());
        args.push(model_value);
    }
    if let Some(host_value) = host.filter(|v| !v.trim().is_empty()) {
        args.push("--host".to_string());
        args.push(host_value);
    }
    if digest_only.unwrap_or(false) {
        args.push("--digest-only".to_string());
    }
    if let Some(q_value) = question.filter(|v| !v.trim().is_empty()) {
        if q_value.len() > 1000 {
            return Err("question exceeds 1000 characters".to_string());
        }
        args.push("--question".to_string());
        args.push(q_value);
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn run_foundation_arena(
    output_dir: String,
    result_files: Vec<String>,
) -> Result<Value, String> {
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    let mut args = vec![
        "foundation-arena".to_string(),
        "--output-dir".to_string(),
        output_dir,
    ];
    if result_files.is_empty() {
        return Err("Select at least one measured foundation evaluation JSON".to_string());
    }
    for result_file in result_files {
        if result_file.trim().is_empty() {
            continue;
        }
        args.push("--result".to_string());
        args.push(result_file);
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn extract_glucofm_embedding(
    csv: String,
    checkpoint: String,
    glucose_column: Option<String>,
    timestamp_column: Option<String>,
) -> Result<Value, String> {
    if csv.trim().is_empty() || checkpoint.trim().is_empty() {
        return Err("A CGM CSV and trained GlucoFM checkpoint are required".to_string());
    }
    let mut args = vec![
        "glucofm-embed".to_string(),
        "--csv".to_string(),
        csv,
        "--checkpoint".to_string(),
        checkpoint,
    ];
    if let Some(column) = glucose_column.filter(|value| !value.trim().is_empty()) {
        args.push("--glucose-column".to_string());
        args.push(column);
    }
    if let Some(column) = timestamp_column.filter(|value| !value.trim().is_empty()) {
        args.push("--timestamp-column".to_string());
        args.push(column);
    }
    run_python_bridge_async(args).await
}

// Each parameter is a distinct named argument the frontend passes via
// invoke(), matching every other Tauri command in this file; bundling them
// into a struct here would be inconsistent with the rest of the file for no
// benefit, so the arg count lint is silenced rather than restructured.
#[allow(clippy::too_many_arguments)]
#[tauri::command]
async fn pretrain_glucofm(
    source: String,
    output_dir: String,
    glucose_column: Option<String>,
    timestamp_column: Option<String>,
    subject_column: Option<String>,
    epochs: Option<i64>,
    batch_size: Option<i64>,
    device: Option<String>,
    seed: Option<i64>,
) -> Result<Value, String> {
    if source.trim().is_empty() || output_dir.trim().is_empty() {
        return Err("A CGM dataset and output directory are required".to_string());
    }
    let mut args = vec![
        "glucofm-pretrain".to_string(),
        "--source".to_string(),
        source,
        "--output-dir".to_string(),
        output_dir,
        "--epochs".to_string(),
        epochs.unwrap_or(120).max(1).to_string(),
        "--batch-size".to_string(),
        batch_size.unwrap_or(128).max(1).to_string(),
        "--device".to_string(),
        device.unwrap_or_else(|| "auto".to_string()),
        "--seed".to_string(),
        seed.unwrap_or(42).to_string(),
    ];
    for (flag, value) in [
        ("--glucose-column", glucose_column),
        ("--timestamp-column", timestamp_column),
        ("--subject-column", subject_column),
    ] {
        if let Some(column) = value.filter(|candidate| !candidate.trim().is_empty()) {
            args.push(flag.to_string());
            args.push(column);
        }
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn load_cgmacros_cohort(
    output_dir: String,
    participants: Option<i64>,
) -> Result<Value, String> {
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    let mut args = vec![
        "cgmacros-cohort".to_string(),
        "--output-dir".to_string(),
        output_dir,
    ];
    if let Some(count) = participants {
        args.push("--participants".to_string());
        args.push(count.to_string());
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn run_fda_safety_benchmark(output_dir: String) -> Result<Value, String> {
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    let args = vec![
        "fda-safety-benchmark".to_string(),
        "--output-dir".to_string(),
        output_dir,
    ];
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn generate_scientific_visualizations(output_dir: String) -> Result<Value, String> {
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    let args = vec![
        "foundation-visualize".to_string(),
        "--output-dir".to_string(),
        output_dir,
    ];
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn generate_eucys_playbook(output_dir: String) -> Result<Value, String> {
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    let args = vec![
        "eucys-playbook".to_string(),
        "--output-dir".to_string(),
        output_dir,
    ];
    run_python_bridge_async(args).await
}

fn validate_forecasting_dataset_kind(dataset: &str) -> Result<String, String> {
    let normalized = dataset.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "ohiot1dm" | "iints_virtual" | "carelink" => Ok(normalized),
        _ => Err(
            "Unsupported forecasting dataset; choose ohiot1dm, iints_virtual, or carelink."
                .to_string(),
        ),
    }
}

fn desktop_compute_args(request: Value) -> Result<Vec<String>, String> {
    let action = request.get("action").and_then(Value::as_str).unwrap_or("");
    if ![
        "nodes", "probe", "refresh", "jobs", "job", "submit", "cancel", "download",
    ]
    .contains(&action)
    {
        return Err("Unsupported remote compute action".to_string());
    }
    let payload = serde_json::to_string(&request).map_err(|err| err.to_string())?;
    if payload.len() > 8192 {
        return Err("Desktop compute request exceeds 8 KiB".to_string());
    }
    Ok(vec![
        "compute-desktop".to_string(),
        "--request".to_string(),
        payload,
    ])
}

#[tauri::command]
async fn remote_compute(request: Value) -> Result<Value, String> {
    run_python_bridge_async(desktop_compute_args(request)?).await
}

#[tauri::command]
async fn forecasting_workbench_status(
    study_dir: Option<String>,
    registry_dir: Option<String>,
) -> Result<Value, String> {
    let mut args = vec!["forecasting-status".to_string()];
    if let Some(dir) = study_dir.filter(|value| !value.trim().is_empty()) {
        args.push("--study-dir".to_string());
        args.push(dir);
    }
    if let Some(reg) = registry_dir.filter(|value| !value.trim().is_empty()) {
        args.push("--registry-dir".to_string());
        args.push(reg);
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn validate_forecasting_dataset(
    dataset: String,
    data_path: Option<String>,
    virtual_subjects: Option<i64>,
    seed: Option<i64>,
    horizon_minutes: Option<i64>,
) -> Result<Value, String> {
    let kind = validate_forecasting_dataset_kind(&dataset)?;
    if matches!(kind.as_str(), "ohiot1dm" | "carelink")
        && data_path
            .as_deref()
            .map(str::trim)
            .unwrap_or_default()
            .is_empty()
    {
        return Err(format!(
            "Dataset '{kind}' requires an explicit local path; synthetic data is never substituted automatically."
        ));
    }
    let bounded_subjects = virtual_subjects.unwrap_or(12).clamp(2, 200);
    let bounded_seed = seed.unwrap_or(42).clamp(0, 2_147_483_647);
    let bounded_horizon = horizon_minutes.unwrap_or(30).clamp(5, 180);
    let mut args = vec![
        "forecasting-validate-data".to_string(),
        "--dataset".to_string(),
        kind,
        "--virtual-subjects".to_string(),
        bounded_subjects.to_string(),
        "--seed".to_string(),
        bounded_seed.to_string(),
        "--horizon-minutes".to_string(),
        bounded_horizon.to_string(),
    ];
    if let Some(path) = data_path.filter(|value| !value.trim().is_empty()) {
        args.push("--data-path".to_string());
        args.push(path);
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn run_forecasting_baselines(
    dataset: String,
    data_path: Option<String>,
    output_dir: String,
    virtual_subjects: Option<i64>,
    seed: Option<i64>,
    horizon_minutes: Option<i64>,
) -> Result<Value, String> {
    let kind = validate_forecasting_dataset_kind(&dataset)?;
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    if matches!(kind.as_str(), "ohiot1dm" | "carelink")
        && data_path
            .as_deref()
            .map(str::trim)
            .unwrap_or_default()
            .is_empty()
    {
        return Err(format!(
            "Dataset '{kind}' requires an explicit local path; synthetic data is never substituted automatically."
        ));
    }
    let mut args = vec![
        "forecasting-run-baselines".to_string(),
        "--dataset".to_string(),
        kind,
        "--output-dir".to_string(),
        output_dir,
        "--virtual-subjects".to_string(),
        virtual_subjects.unwrap_or(12).clamp(2, 200).to_string(),
        "--seed".to_string(),
        seed.unwrap_or(42).clamp(0, 2_147_483_647).to_string(),
        "--horizon-minutes".to_string(),
        horizon_minutes.unwrap_or(30).clamp(5, 180).to_string(),
    ];
    if let Some(path) = data_path.filter(|value| !value.trim().is_empty()) {
        args.push("--data-path".to_string());
        args.push(path);
    }
    run_python_bridge_async(args).await
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
async fn run_forecasting_study(
    dataset: String,
    data_path: Option<String>,
    output_dir: String,
    seeds: Option<String>,
    epochs: Option<i64>,
    virtual_subjects: Option<i64>,
    seed: Option<i64>,
    horizon_minutes: Option<i64>,
    include_robustness: Option<bool>,
    include_edge: Option<bool>,
) -> Result<Value, String> {
    let kind = validate_forecasting_dataset_kind(&dataset)?;
    if output_dir.trim().is_empty() {
        return Err("output_dir is required".to_string());
    }
    if matches!(kind.as_str(), "ohiot1dm" | "carelink")
        && data_path
            .as_deref()
            .map(str::trim)
            .unwrap_or_default()
            .is_empty()
    {
        return Err(format!(
            "Dataset '{kind}' requires an explicit local path; synthetic data is never substituted automatically."
        ));
    }
    let seed_csv = seeds
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| "11,23,42,67,89".to_string());
    if !seed_csv
        .chars()
        .all(|ch| ch.is_ascii_digit() || ch == ',' || ch == ' ')
    {
        return Err("Seeds must be comma-separated non-negative integers.".to_string());
    }
    let mut args = vec![
        "forecasting-train-study".to_string(),
        "--dataset".to_string(),
        kind,
        "--output-dir".to_string(),
        output_dir,
        "--seeds".to_string(),
        seed_csv,
        "--epochs".to_string(),
        epochs.unwrap_or(35).clamp(1, 500).to_string(),
        "--virtual-subjects".to_string(),
        virtual_subjects.unwrap_or(12).clamp(2, 200).to_string(),
        "--seed".to_string(),
        seed.unwrap_or(42).clamp(0, 2_147_483_647).to_string(),
        "--horizon-minutes".to_string(),
        horizon_minutes.unwrap_or(30).clamp(5, 180).to_string(),
    ];
    if let Some(path) = data_path.filter(|value| !value.trim().is_empty()) {
        args.push("--data-path".to_string());
        args.push(path);
    }
    if !include_robustness.unwrap_or(true) {
        args.push("--skip-robustness".to_string());
    }
    if !include_edge.unwrap_or(true) {
        args.push("--skip-edge".to_string());
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn benchmark_forecasting_edge(
    bundle_path: String,
    warmup: Option<i64>,
    runs: Option<i64>,
    idle_power_mw: Option<f64>,
    output_json: Option<String>,
) -> Result<Value, String> {
    if bundle_path.trim().is_empty() {
        return Err("bundle_path is required".to_string());
    }
    let idle = idle_power_mw.unwrap_or(0.0);
    if !idle.is_finite() || !(0.0..=100_000.0).contains(&idle) {
        return Err("idle_power_mw must be finite and between 0 and 100,000 mW".to_string());
    }
    let mut args = vec![
        "forecasting-edge-benchmark".to_string(),
        "--bundle-path".to_string(),
        bundle_path,
        "--warmup".to_string(),
        warmup.unwrap_or(30).clamp(1, 5_000).to_string(),
        "--runs".to_string(),
        runs.unwrap_or(300).clamp(10, 50_000).to_string(),
        "--idle-power-mw".to_string(),
        idle.to_string(),
    ];
    if let Some(out) = output_json.filter(|value| !value.trim().is_empty()) {
        args.push("--output-json".to_string());
        args.push(out);
    }
    run_python_bridge_async(args).await
}

#[tauri::command]
async fn predict_forecasting_window(
    study_dir: Option<String>,
    values: Vec<f64>,
    perturbation: Option<String>,
    severity: Option<f64>,
    horizon_minutes: Option<i64>,
) -> Result<Value, String> {
    if values.len() != 12 {
        return Err(
            "Exactly 12 five-minute CGM samples (55.0 min elapsed span) are required.".to_string(),
        );
    }
    for (idx, val) in values.iter().enumerate() {
        if !val.is_finite() || !(*val >= 20.0 && *val <= 600.0) {
            return Err(format!(
                "Sample #{} is outside physiological CGM bounds [20, 600] mg/dL.",
                idx + 1
            ));
        }
    }
    let pert = perturbation
        .unwrap_or_else(|| "clean".to_string())
        .trim()
        .to_ascii_lowercase();
    if !matches!(
        pert.as_str(),
        "clean" | "dropout_locf" | "sensor_noise" | "sensor_delay" | "compression_pisa"
    ) {
        return Err("Unsupported perturbation family.".to_string());
    }
    let sev = severity.unwrap_or(0.0);
    if !sev.is_finite() || !(0.0..=180.0).contains(&sev) {
        return Err("Perturbation severity must be finite and between 0 and 180.".to_string());
    }
    let csv_values = values
        .iter()
        .map(|val| format!("{val:.4}"))
        .collect::<Vec<_>>()
        .join(",");
    let mut args = vec![
        "forecasting-predict-window".to_string(),
        "--values".to_string(),
        csv_values,
        "--perturbation".to_string(),
        pert,
        "--severity".to_string(),
        sev.to_string(),
        "--horizon-minutes".to_string(),
        horizon_minutes.unwrap_or(30).clamp(5, 180).to_string(),
    ];
    if let Some(dir) = study_dir.filter(|value| !value.trim().is_empty()) {
        args.push("--study-dir".to_string());
        args.push(dir);
    }
    run_python_bridge_async(args).await
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct McuInt8FanRequest {
    values: Vec<f64>,
    perturbation: Option<String>,
    severity: Option<f64>,
    basal_u_hr: Option<f64>,
    bolus_u: Option<f64>,
    bolus_minutes_ago: Option<i64>,
    meal_carbs_g: Option<f64>,
    meal_minutes_ago: Option<i64>,
    minute_of_day: Option<i64>,
}

fn deterministic_ar1_sensor_noise(sd_mgdl: f32) -> [f32; 12] {
    // Deterministic SplitMix64 + Box-Muller AR(1) (phi=0.70) matching SDK robustness suite
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15 ^ (sd_mgdl.to_bits() as u64);
    let mut next_u01 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    };
    let mut normals = [0.0_f32; 12];
    for idx in (0..12).step_by(2) {
        let u1 = next_u01().clamp(1e-12, 1.0 - 1e-12);
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        normals[idx] = (r * theta.cos()) as f32;
        normals[idx + 1] = (r * theta.sin()) as f32;
    }
    let phi = 0.70_f32;
    let innov_sd = sd_mgdl * (1.0 - phi * phi).sqrt();
    let mut out = [0.0_f32; 12];
    out[0] = sd_mgdl * normals[0];
    for t in 1..12 {
        out[t] = phi * out[t - 1] + innov_sd * normals[t];
    }
    out
}

fn apply_mcu_cgm_perturbation(
    clean: &[f32; 12],
    pert: &str,
    sev: f32,
) -> ([f32; 12], &'static str, String) {
    if pert == "clean" || sev <= 0.0 {
        return (*clean, "complete", "Clean sensor (0 fault)".to_string());
    }
    let mut out = *clean;
    match pert {
        "dropout_locf" => {
            let drop_steps = ((sev / 5.0).round() as usize).clamp(1, 11);
            let anchor = 11 - drop_steps;
            let hold = out[anchor];
            for slot in out.iter_mut().skip(anchor + 1) {
                *slot = hold;
            }
            (
                out,
                "locf_imputed",
                format!("{} min signal dropout + causal LOCF", drop_steps * 5),
            )
        }
        "sensor_noise" => {
            let noise = deterministic_ar1_sensor_noise(sev);
            for t in 0..12 {
                out[t] = (out[t] + noise[t]).clamp(20.0, 600.0);
            }
            (
                out,
                "degraded",
                format!("AR(1) sensor noise (SD {:.0} mg/dL)", sev),
            )
        }
        "sensor_delay" => {
            let shift = ((sev / 5.0).round() as usize).clamp(1, 11);
            out[..shift].fill(clean[0]);
            out[shift..12].copy_from_slice(&clean[..(12 - shift)]);
            (
                out,
                "degraded",
                format!("{} min delayed interstitial/BLE lag", shift * 5),
            )
        }
        "compression_pisa" => {
            let env = [0.28_f32, 0.68_f32, 0.94_f32, 1.00_f32];
            for (k, factor) in env.iter().enumerate() {
                let idx = 8 + k;
                out[idx] = (out[idx] - sev * factor).clamp(20.0, 600.0);
            }
            (
                out,
                "degraded",
                format!("-{:.0} mg/dL nocturnal PISA sensor compression", sev),
            )
        }
        _ => (*clean, "complete", "Clean sensor (0 fault)".to_string()),
    }
}

fn evaluate_mcu_int8_fan_sync(request: McuInt8FanRequest) -> Result<Value, String> {
    use iints_mcu_glucose_int8::{
        micro_c12_fault_kd, micro_c12_std, nano_c8_fault_kd, physics_gate_hybrid,
    };

    if request.values.len() != 12 {
        return Err(
            "Exactly 12 five-minute CGM samples (55.0 min elapsed span) are required.".to_string(),
        );
    }
    let mut clean_g = [0.0_f32; 12];
    for (idx, val) in request.values.iter().enumerate() {
        if !val.is_finite() || !(*val >= 20.0 && *val <= 600.0) {
            return Err(format!(
                "Sample #{} is outside physiological CGM bounds [20, 600] mg/dL.",
                idx + 1
            ));
        }
        clean_g[idx] = *val as f32;
    }

    let pert = request
        .perturbation
        .unwrap_or_else(|| "clean".to_string())
        .trim()
        .to_ascii_lowercase();
    if !matches!(
        pert.as_str(),
        "clean" | "dropout_locf" | "sensor_noise" | "sensor_delay" | "compression_pisa"
    ) {
        return Err("Unsupported perturbation family.".to_string());
    }
    let sev = request.severity.unwrap_or(0.0);
    if !sev.is_finite() || !(0.0..=180.0).contains(&sev) {
        return Err("Perturbation severity must be finite and between 0 and 180.".to_string());
    }

    let basal_u_hr = request.basal_u_hr.unwrap_or(0.85);
    let bolus_u = request.bolus_u.unwrap_or(0.0);
    let meal_carbs_g = request.meal_carbs_g.unwrap_or(0.0);
    if !basal_u_hr.is_finite() || !(0.0..=15.0).contains(&basal_u_hr) {
        return Err("Basal rate must lie in [0, 15] U/hr.".to_string());
    }
    if !bolus_u.is_finite() || !(0.0..=30.0).contains(&bolus_u) {
        return Err("Bolus insulin must lie in [0, 30] U.".to_string());
    }
    if !meal_carbs_g.is_finite() || !(0.0..=250.0).contains(&meal_carbs_g) {
        return Err("Meal carbohydrates must lie in [0, 250] g.".to_string());
    }
    let bolus_ago = request.bolus_minutes_ago.unwrap_or(20).clamp(0, 355);
    let meal_ago = request.meal_minutes_ago.unwrap_or(30).clamp(0, 355);
    let origin_mod = request.minute_of_day.unwrap_or(480).rem_euclid(1440);

    // Step 16-byte causal Hovorka/Wilinska PK/PD state over 6-hour past grid (72 x 5-min ticks: -355m..0m)
    let bolus_tick = (71 - ((bolus_ago + 2) / 5)).clamp(0, 71) as usize;
    let meal_tick = (71 - ((meal_ago + 2) / 5)).clamp(0, 71) as usize;
    let mut pkpd_state = micro_c12_fault_kd::PkpdState::default();
    let mut exo_window = [[0.0_f32; 6]; 12];
    for tick in 0..72usize {
        let mins_before_origin = ((71 - tick) * 5) as i64;
        let mod_tick = (origin_mod - mins_before_origin).rem_euclid(1440) as u16;
        let b_imp = if bolus_u > 0.0 && tick == bolus_tick {
            bolus_u as f32
        } else {
            0.0
        };
        let c_imp = if meal_carbs_g > 0.0 && tick == meal_tick {
            meal_carbs_g as f32
        } else {
            0.0
        };
        let exo6 = micro_c12_fault_kd::pkpd_step(
            &mut pkpd_state,
            basal_u_hr as f32,
            b_imp,
            c_imp,
            mod_tick,
        );
        if tick >= 60 {
            exo_window[tick - 60] = exo6;
        }
    }

    let (pert_g, input_quality, pert_label) =
        apply_mcu_cgm_perturbation(&clean_g, &pert, sev as f32);

    let mut clean_raw = [[0.0_f32; 7]; 12];
    let mut pert_raw = [[0.0_f32; 7]; 12];
    for t in 0..12 {
        clean_raw[t][0] = clean_g[t];
        pert_raw[t][0] = pert_g[t];
        for e in 0..6 {
            clean_raw[t][1 + e] = exo_window[t][e];
            pert_raw[t][1 + e] = exo_window[t][e];
        }
    }

    macro_rules! eval_tier {
        ($mod_ident:ident, $key:expr, $label:expr, $fault_hardened:expr) => {{
            debug_assert!(!$mod_ident::CLINICAL_USE && !$mod_ident::MEDICAL_DEVICE);
            let fc_clean = $mod_ident::predict_physical_window(&clean_raw);
            let t0 = Instant::now();
            let mut fc_pert = $mod_ident::predict_physical_window(&pert_raw);
            for _ in 1..32 {
                fc_pert = std::hint::black_box($mod_ident::predict_physical_window(
                    std::hint::black_box(&pert_raw),
                ));
            }
            let latency_us = (t0.elapsed().as_secs_f64() * 1.0e6) / 32.0;
            let mut delta_med = [0.0_f32; 4];
            for h in 0..4 {
                delta_med[h] = fc_pert.median_mgdl[h] - fc_clean.median_mgdl[h];
            }
            json!({
                "key": $key,
                "model_id": $mod_ident::MODEL_ID,
                "label": $label,
                "fault_hardened": $fault_hardened,
                "n_parameters": $mod_ident::N_PARAMETERS,
                "rom_bytes": $mod_ident::TOTAL_INT8_ROM_BYTES,
                "pkpd_sram_bytes": std::mem::size_of::<$mod_ident::PkpdState>(),
                "latency_us": latency_us,
                "clean_quantiles_mgdl": fc_clean.quantiles_mgdl,
                "perturbed_quantiles_mgdl": fc_pert.quantiles_mgdl,
                "clean_median_mgdl": fc_clean.median_mgdl,
                "perturbed_median_mgdl": fc_pert.median_mgdl,
                "delta_median_mgdl": delta_med,
                "pi90_lower_mgdl": fc_pert.pi90_lower_mgdl,
                "pi90_upper_mgdl": fc_pert.pi90_upper_mgdl,
                "clean_hypo_prob": fc_clean.hypo_prob,
                "hypo_prob": fc_pert.hypo_prob,
            })
        }};
    }

    let m_micro_fkd = eval_tier!(
        micro_c12_fault_kd,
        "micro_c12_fault_kd",
        "Micro-C12 Fault-Hardened INT8 (1,964 B)",
        true
    );
    let m_nano_fkd = eval_tier!(
        nano_c8_fault_kd,
        "nano_c8_fault_kd",
        "Nano-C8 Fault-Hardened INT8 (1,216 B)",
        true
    );
    let m_micro_std = eval_tier!(
        micro_c12_std,
        "micro_c12_std",
        "Micro-C12 Standard INT8 (1,964 B)",
        false
    );

    const _: () =
        assert!(!physics_gate_hybrid::CLINICAL_USE && !physics_gate_hybrid::MEDICAL_DEVICE);
    let (fc_hyb_clean, _) = physics_gate_hybrid::predict_physical_window(&clean_raw);
    let t0_hyb = Instant::now();
    let (mut fc_hyb_pert, mut hyb_diag) = physics_gate_hybrid::predict_physical_window(&pert_raw);
    for _ in 1..32 {
        let res_h = std::hint::black_box(physics_gate_hybrid::predict_physical_window(
            std::hint::black_box(&pert_raw),
        ));
        fc_hyb_pert = res_h.0;
        hyb_diag = res_h.1;
    }
    let hyb_lat_us = (t0_hyb.elapsed().as_secs_f64() * 1.0e6) / 32.0;
    let mut hyb_delta_med = [0.0_f32; 4];
    for h in 0..4 {
        hyb_delta_med[h] = fc_hyb_pert.median_mgdl[h] - fc_hyb_clean.median_mgdl[h];
    }
    let m_physics_gated = json!({
        "key": "physics_gated_hybrid",
        "model_id": physics_gate_hybrid::MODEL_ID,
        "label": "Physics-Gated Lazy Hybrid INT8 (3,196 B · 0 clean trade-off)",
        "fault_hardened": true,
        "n_parameters": physics_gate_hybrid::N_PARAMETERS,
        "rom_bytes": physics_gate_hybrid::TOTAL_INT8_ROM_BYTES,
        "pkpd_sram_bytes": std::mem::size_of::<micro_c12_std::PkpdState>(),
        "latency_us": hyb_lat_us,
        "gate_activation": hyb_diag.gate,
        "fault_branch_executed": hyb_diag.fault_branch_executed,
        "clean_quantiles_mgdl": fc_hyb_clean.quantiles_mgdl,
        "perturbed_quantiles_mgdl": fc_hyb_pert.quantiles_mgdl,
        "clean_median_mgdl": fc_hyb_clean.median_mgdl,
        "perturbed_median_mgdl": fc_hyb_pert.median_mgdl,
        "delta_median_mgdl": hyb_delta_med,
        "pi90_lower_mgdl": fc_hyb_pert.pi90_lower_mgdl,
        "pi90_upper_mgdl": fc_hyb_pert.pi90_upper_mgdl,
        "clean_hypo_prob": fc_hyb_clean.hypo_prob,
        "hypo_prob": fc_hyb_pert.hypo_prob,
    });

    let exo_origin = exo_window[11];
    Ok(json!({
        "clinical_use": false,
        "medical_device": false,
        "is_synthetic": false,
        "trained_cohort": "ohiot1dm_n12",
        "engine": "rust_nostd_int8_native",
        "sample_offsets_minutes": [-55, -50, -45, -40, -35, -30, -25, -20, -15, -10, -5, 0],
        "horizons_minutes": micro_c12_fault_kd::HORIZONS_MINUTES,
        "perturbation": pert,
        "severity": sev,
        "input_quality": input_quality,
        "perturbation_label": pert_label,
        "clean_window_mgdl": clean_g,
        "perturbed_window_mgdl": pert_g,
        "physics_gate": {
            "gate": hyb_diag.gate,
            "s_flat": hyb_diag.s_flat,
            "s_rough": hyb_diag.s_rough,
            "s_pisa": hyb_diag.s_pisa,
            "fault_branch_executed": hyb_diag.fault_branch_executed,
        },
        "pkpd_origin_state": {
            "iob_units": exo_origin[0],
            "insulin_activity": exo_origin[1],
            "cob_grams": exo_origin[2],
            "carb_ra": exo_origin[3],
            "minute_of_day": origin_mod,
            "basal_u_hr": basal_u_hr,
            "bolus_u": bolus_u,
            "bolus_minutes_ago": bolus_ago,
            "meal_carbs_g": meal_carbs_g,
            "meal_minutes_ago": meal_ago,
        },
        "models": [m_physics_gated, m_micro_fkd, m_nano_fkd, m_micro_std],
    }))
}

#[tauri::command]
fn predict_mcu_int8_fan(request: McuInt8FanRequest) -> Result<Value, String> {
    evaluate_mcu_int8_fan_sync(request)
}

#[tauri::command]
async fn open_path(path: String) -> Result<(), String> {
    open_path_allowlisted(path).await
}

#[tauri::command]
async fn reveal_path(path: String) -> Result<(), String> {
    reveal_path_allowlisted(path).await
}

#[tauri::command]
async fn open_external_url(url: String) -> Result<(), String> {
    open_external_url_allowlisted(url).await
}

#[tauri::command]
async fn open_sdk_update_terminal() -> Result<(), String> {
    open_sdk_update_terminal_allowlisted().await
}

async fn open_path_allowlisted(path: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let resolved = resolve_user_path(&path)?;
        validate_open_target(&resolved)?;
        open_with_platform(&resolved)
    })
    .await
    .map_err(|error| format!("Open-path task failed: {error}"))?
}

async fn reveal_path_allowlisted(path: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let resolved = resolve_user_path(&path)?;
        validate_open_target(&resolved)?;
        reveal_with_platform(&resolved)
    })
    .await
    .map_err(|error| format!("Reveal-path task failed: {error}"))?
}

async fn open_external_url_allowlisted(url: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        validate_external_url(&url)?;
        open_url_with_platform(&url)
    })
    .await
    .map_err(|error| format!("Open-url task failed: {error}"))?
}

async fn open_sdk_update_terminal_allowlisted() -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let command = build_sdk_maintenance_command_text()?;
        open_terminal_with_command(&command)
    })
    .await
    .map_err(|error| format!("Open-update-terminal task failed: {error}"))?
}

fn resolve_user_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Path is required.".to_string());
    }
    let expanded = if trimmed == "~" || trimmed.starts_with("~/") || trimmed.starts_with("~\\") {
        let home = home_dir().ok_or_else(|| "Could not resolve the home directory.".to_string())?;
        if trimmed.len() == 1 {
            home
        } else {
            home.join(&trimmed[2..])
        }
    } else {
        PathBuf::from(trimmed)
    };
    expanded.canonicalize().map_err(|error| {
        format!(
            "Cannot open path because it does not exist: {} ({error})",
            expanded.display()
        )
    })
}

fn home_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        env::var_os("USERPROFILE").map(PathBuf::from)
    } else {
        env::var_os("HOME").map(PathBuf::from)
    }
}

fn managed_python_engine_root() -> Option<PathBuf> {
    home_dir().map(|home| managed_python_engine_root_for(&home))
}

fn managed_python_engine_path() -> Option<PathBuf> {
    managed_python_engine_root().map(|root| managed_python_engine_path_for(&root))
}

fn managed_python_engine_root_for(home: &Path) -> PathBuf {
    home.join(".iints-af").join("python-engine")
}

fn managed_python_engine_path_for(root: &Path) -> PathBuf {
    if cfg!(windows) {
        root.join("Scripts").join("python.exe")
    } else {
        root.join("bin").join("python")
    }
}

fn validate_external_url(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with("https://") {
        return Err("Only HTTPS evidence links are allowed.".to_string());
    }
    let host = extract_https_host(trimmed)?;
    const ALLOWED_EXTERNAL_HOSTS: &[&str] = &[
        "alphafold.ebi.ac.uk",
        "rest.ensembl.org",
        "platform.opentargets.org",
        "platform-docs.opentargets.org",
        "reactome.org",
        "www.rcsb.org",
        "data.rcsb.org",
        "search.rcsb.org",
        "www.uniprot.org",
        "rest.uniprot.org",
        "www.proteinatlas.org",
        "gtexportal.org",
        "www.ebi.ac.uk",
        "www.biomodels.org",
        "chembl.gitbook.io",
        "api.pharmgkb.org",
        "string-db.org",
        "clinicaltables.nlm.nih.gov",
        "www.ncbi.nlm.nih.gov",
        "pubmed.ncbi.nlm.nih.gov",
        "www.researchobject.org",
        "www.nature.com",
        "sed-ml.org",
        "sbml.org",
        "libroadrunner.readthedocs.io",
        "copasi.org",
        "opencor.ws",
        "models.physiomeproject.org",
        "fmi-standard.org",
        "fmpy.readthedocs.io",
        "www.bindingdb.org",
        "clinicaltrials.gov",
        "zenodo.org",
        "developers.zenodo.org",
        "github.com",
        "python35.github.io",
        "iints.org",
        "www.iints.org",
    ];
    if ALLOWED_EXTERNAL_HOSTS.contains(&host.as_str()) {
        Ok(())
    } else {
        Err(format!(
            "Refusing to open non-allowlisted external evidence host: {host}"
        ))
    }
}

fn extract_https_host(raw: &str) -> Result<String, String> {
    let without_scheme = raw
        .strip_prefix("https://")
        .ok_or_else(|| "Only HTTPS evidence links are allowed.".to_string())?;
    let authority = without_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .trim();
    if authority.is_empty() {
        return Err("Evidence URL is missing a host.".to_string());
    }
    if authority.contains('@') {
        return Err("Evidence URLs with user information are not allowed.".to_string());
    }
    let host = authority
        .split(':')
        .next()
        .unwrap_or("")
        .trim()
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host.is_empty() {
        Err("Evidence URL is missing a host.".to_string())
    } else {
        Ok(host)
    }
}

fn validate_open_target(path: &Path) -> Result<(), String> {
    if path.is_dir() {
        return Ok(());
    }
    if !path.is_file() {
        return Err(format!(
            "Open target is not a regular file or folder: {}",
            path.display()
        ));
    }
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    const SAFE_EXTENSIONS: &[&str] = &[
        "csv", "json", "md", "pdf", "png", "jpg", "jpeg", "svg", "html", "htm", "txt", "log",
        "cif", "mmcif",
    ];
    if SAFE_EXTENSIONS.contains(&extension.as_str()) {
        Ok(())
    } else {
        Err(format!(
            "Refusing to open unsupported file type '.{}'. Open the containing folder instead.",
            extension
        ))
    }
}

fn build_sdk_update_command_parts() -> Result<Vec<String>, String> {
    let candidate = python_candidates()
        .into_iter()
        .find(|candidate| {
            python_candidate_is_supported(candidate) && python_candidate_has_iints_sdk(candidate)
        })
        .ok_or_else(|| {
            "Could not find a Python 3.11-3.14 interpreter with iints-sdk-python35 installed. Set IINTS_PYTHON to the correct executable before updating.".to_string()
        })?;
    let mut parts = vec![candidate.program];
    parts.extend(candidate.prefix_args);
    parts.extend([
        "-m".to_string(),
        "pip".to_string(),
        "install".to_string(),
        "-U".to_string(),
        "iints-sdk-python35[desktop-all]".to_string(),
    ]);
    Ok(parts)
}

fn python_candidate_has_iints_sdk(candidate: &PythonCandidate) -> bool {
    let mut command = Command::new(&candidate.program);
    command.args(&candidate.prefix_args);
    command.args([
        "-c",
        "import importlib.metadata; importlib.metadata.version('iints-sdk-python35'); import iints_desktop.tauri_bridge",
    ]);
    command.env("PYTHONUTF8", "1");
    command.stdout(Stdio::null()).stderr(Stdio::null());
    command
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn python_candidate_is_supported(candidate: &PythonCandidate) -> bool {
    let mut command = Command::new(&candidate.program);
    command.args(&candidate.prefix_args);
    command.args([
        "-c",
        "import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 15) else 1)",
    ]);
    command.stdout(Stdio::null()).stderr(Stdio::null());
    command
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn quote_posix_arg(value: &str) -> String {
    if value.is_empty() {
        return "''".to_string();
    }
    if value
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || "-_./:=+,@%".contains(ch))
    {
        return value.to_string();
    }
    format!("'{}'", value.replace('\'', "'\"'\"'"))
}

fn quote_cmd_arg(value: &str) -> String {
    if value.is_empty() {
        return "\"\"".to_string();
    }
    if !value
        .chars()
        .any(|ch| matches!(ch, ' ' | '\t' | '"' | '&' | '|' | '<' | '>' | '^'))
    {
        return value.to_string();
    }
    format!("\"{}\"", value.replace('"', "\\\""))
}

fn program_on_path(program: &str) -> bool {
    let Some(paths) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&paths).any(|dir| {
        let candidate = dir.join(program);
        if candidate.is_file() {
            return true;
        }
        if cfg!(target_os = "windows") {
            return dir.join(format!("{program}.exe")).is_file();
        }
        false
    })
}

fn build_sdk_update_command_text() -> Result<String, String> {
    let parts = build_sdk_update_command_parts()?;
    if cfg!(target_os = "windows") {
        Ok(parts
            .iter()
            .map(|part| quote_cmd_arg(part))
            .collect::<Vec<_>>()
            .join(" "))
    } else {
        Ok(parts
            .iter()
            .map(|part| quote_posix_arg(part))
            .collect::<Vec<_>>()
            .join(" "))
    }
}

fn build_sdk_install_command_text() -> Result<String, String> {
    let engine_root = managed_python_engine_root().ok_or_else(|| {
        "Could not resolve the home directory for the private Python engine.".to_string()
    })?;
    let engine_python = managed_python_engine_path()
        .ok_or_else(|| "Could not resolve the private Python engine executable.".to_string())?;
    let engine_candidate = PythonCandidate {
        program: engine_python.to_string_lossy().into_owned(),
        prefix_args: Vec::new(),
    };
    let engine_is_usable =
        engine_python.is_file() && python_candidate_is_supported(&engine_candidate);
    let install_parts = [
        engine_python.to_string_lossy().into_owned(),
        "-m".to_string(),
        "pip".to_string(),
        "install".to_string(),
        "--upgrade".to_string(),
        "pip".to_string(),
        "iints-sdk-python35[desktop-all]".to_string(),
    ];
    let quote = |value: &str| {
        if cfg!(windows) {
            quote_cmd_arg(value)
        } else {
            quote_posix_arg(value)
        }
    };

    let install_command = install_parts
        .iter()
        .map(|part| quote(part))
        .collect::<Vec<_>>()
        .join(" ");
    if engine_is_usable {
        return Ok(install_command);
    }

    let candidate = python_candidates()
        .into_iter()
        .filter(|item| item.program != engine_candidate.program)
        .find(python_candidate_is_supported)
        .ok_or_else(|| {
            "Python 3.11-3.14 was not found. Install a current Python from https://www.python.org/downloads/ and then use this button again.".to_string()
        })?;
    let mut create_parts = vec![candidate.program];
    create_parts.extend(candidate.prefix_args);
    create_parts.extend([
        "-m".to_string(),
        "venv".to_string(),
        "--clear".to_string(),
        engine_root.to_string_lossy().into_owned(),
    ]);
    let create_command = create_parts
        .iter()
        .map(|part| quote(part))
        .collect::<Vec<_>>()
        .join(" ");
    Ok(format!("{create_command} && {install_command}"))
}

fn build_sdk_maintenance_command_text() -> Result<String, String> {
    match build_sdk_update_command_text() {
        Ok(command) => Ok(command),
        Err(_) => build_sdk_install_command_text(),
    }
}

fn escape_applescript_string(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

fn open_terminal_with_command(command_text: &str) -> Result<(), String> {
    if cfg!(target_os = "macos") {
        let held_command = format!(
            "{}; echo; echo 'IINTS Python engine maintenance finished. Return to the app and choose Refresh versions.'; exec zsh",
            command_text
        );
        let script = format!(
            "tell application \"Terminal\" to do script \"{}\"",
            escape_applescript_string(&held_command)
        );
        Command::new("osascript")
            .args(["-e", &script])
            .spawn()
            .map(|_| ())
            .map_err(|error| format!("Could not open Terminal.app: {error}"))
    } else if cfg!(target_os = "windows") {
        Command::new("cmd.exe")
            .args([
                "/c",
                "start",
                "IINTS SDK Update",
                "cmd.exe",
                "/k",
                command_text,
            ])
            .spawn()
            .map(|_| ())
            .map_err(|error| format!("Could not open Windows terminal: {error}"))
    } else {
        let held_command = format!(
            "{}; echo; echo 'IINTS update finished. You may close this terminal.'; exec bash",
            command_text
        );
        let terminals: [(&str, Vec<&str>); 6] = [
            (
                "x-terminal-emulator",
                vec!["-e", "bash", "-lc", held_command.as_str()],
            ),
            (
                "gnome-terminal",
                vec!["--", "bash", "-lc", held_command.as_str()],
            ),
            ("konsole", vec!["-e", "bash", "-lc", held_command.as_str()]),
            (
                "xfce4-terminal",
                vec!["-x", "bash", "-lc", held_command.as_str()],
            ),
            ("xterm", vec!["-e", "bash", "-lc", held_command.as_str()]),
            (
                "alacritty",
                vec!["-e", "bash", "-lc", held_command.as_str()],
            ),
        ];
        for (program, args) in terminals {
            if program_on_path(program) {
                return Command::new(program)
                    .args(args)
                    .spawn()
                    .map(|_| ())
                    .map_err(|error| format!("Could not open {program}: {error}"));
            }
        }
        Err("No supported Linux terminal emulator was found.".to_string())
    }
}

fn open_url_with_platform(url: &str) -> Result<(), String> {
    let mut command = if cfg!(target_os = "macos") {
        let mut command = Command::new("open");
        command.arg(url);
        command
    } else if cfg!(target_os = "windows") {
        let mut command = Command::new("explorer");
        command.arg(url);
        command
    } else {
        let mut command = Command::new("xdg-open");
        command.arg(url);
        command
    };
    command
        .spawn()
        .map(|_| ())
        .map_err(|error| format!("Could not open evidence URL {url}: {error}"))
}

fn open_with_platform(path: &Path) -> Result<(), String> {
    let mut command = if cfg!(target_os = "macos") {
        let mut command = Command::new("open");
        command.arg(path);
        command
    } else if cfg!(target_os = "windows") {
        let mut command = Command::new("explorer");
        command.arg(path);
        command
    } else {
        let mut command = Command::new("xdg-open");
        command.arg(path);
        command
    };
    command
        .spawn()
        .map(|_| ())
        .map_err(|error| format!("Could not open {}: {error}", path.display()))
}

fn reveal_with_platform(path: &Path) -> Result<(), String> {
    let mut command = if cfg!(target_os = "macos") {
        let mut command = Command::new("open");
        command.args(["-R"]);
        command.arg(path);
        command
    } else if cfg!(target_os = "windows") {
        let mut command = Command::new("explorer");
        command.arg(format!("/select,{}", path.display()));
        command
    } else {
        let mut command = Command::new("xdg-open");
        command.arg(path.parent().unwrap_or(path));
        command
    };
    command
        .spawn()
        .map(|_| ())
        .map_err(|error| format!("Could not reveal {}: {error}", path.display()))
}

// tauri-plugin-updater's macOS install path extracts the downloaded update
// into the OS default temp directory, then does a plain `std::fs::rename`
// into the app's own location -- with no same-filesystem check or fallback
// (its Linux AppImage path has both; see its install_appimage). A `rename`
// across filesystems always fails with EXDEV/"Cross-device link", which is
// exactly what happens whenever the app is *not* running from the same
// volume as the system temp directory -- for example a copy run directly
// from an external drive rather than /Applications. `tempfile` (which the
// plugin uses internally) honors `$TMPDIR` on Unix, so pointing it at a
// folder next to the running app bundle keeps both sides of that rename on
// the same filesystem, unconditionally. A no-op wherever the running binary
// isn't inside a `.app` bundle (Windows, Linux, `cargo run` in development).
/// The temp directory the updater should use, guaranteed to share a
/// filesystem with `exe_path`'s `.app` bundle -- `None` when `exe_path`
/// isn't inside one (Windows, Linux, or a `cargo run` dev build), in which
/// case the caller leaves `$TMPDIR` untouched.
fn updater_tmp_dir_for_exe(exe_path: &Path) -> Option<PathBuf> {
    let app_bundle = exe_path
        .ancestors()
        .find(|path| path.extension().is_some_and(|ext| ext == "app"))?;
    Some(app_bundle.parent()?.join(".iints-af-update-tmp"))
}

fn configure_updater_tmp_dir_for_cross_volume_installs() {
    let Ok(exe_path) = env::current_exe() else {
        return;
    };
    let Some(tmp_dir) = updater_tmp_dir_for_exe(&exe_path) else {
        return;
    };
    if fs::create_dir_all(&tmp_dir).is_ok() {
        env::set_var("TMPDIR", &tmp_dir);
    }
}

fn main() {
    if env::args().any(|argument| argument == "--smoke") {
        println!("IINTS-AF Research Workbench smoke check passed");
        return;
    }
    configure_updater_tmp_dir_for_cross_volume_installs();
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .invoke_handler(tauri::generate_handler![
            desktop_status,
            desktop_app_info,
            list_workflows,
            desktop_diagnostics,
            desktop_update_info,
            list_molecule_assets,
            generate_molecule_pae,
            list_evidence_connectors,
            run_genomics_simulation,
            run_tissue_stress,
            mechanistic_engine_status,
            inspect_mechanistic_model,
            run_mechanistic_model,
            cross_scale_engine_status,
            inspect_copasi_model,
            run_copasi_analysis,
            inspect_cellml_reference,
            validate_cellml_reference,
            inspect_fmu_model,
            run_fmi_model,
            query_bindingdb_evidence,
            run_workflow,
            start_workflow_job,
            workflow_job_status,
            cancel_workflow_job,
            preview_results,
            compartment_timeline,
            run_history,
            certify_mdmp,
            export_academic_bundle,
            check_local_ai,
            list_local_ai_models,
            start_local_ai,
            ask_local_ai,
            explain_results_medgemma,
            open_path,
            reveal_path,
            open_external_url,
            open_sdk_update_terminal,
            run_foundation_arena,
            extract_glucofm_embedding,
            pretrain_glucofm,
            load_cgmacros_cohort,
            run_fda_safety_benchmark,
            generate_scientific_visualizations,
            generate_eucys_playbook,
            forecasting_workbench_status,
            remote_compute,
            validate_forecasting_dataset,
            run_forecasting_baselines,
            run_forecasting_study,
            benchmark_forecasting_edge,
            predict_forecasting_window,
            predict_mcu_int8_fan
        ])
        .run(tauri::generate_context!())
        .expect("error while running IINTS-AF Tauri desktop");
}

#[cfg(test)]
mod tests {
    #[test]
    fn desktop_compute_only_accepts_bounded_allowlisted_requests() {
        let args = super::desktop_compute_args(serde_json::json!({"action":"nodes"})).unwrap();
        assert_eq!(args[0], "compute-desktop");
        assert_eq!(args.len(), 3);
        assert!(super::desktop_compute_args(serde_json::json!({"action":"shell"})).is_err());
        assert!(super::desktop_compute_args(
            serde_json::json!({"action":"submit", "payload":"x".repeat(8192)})
        )
        .is_err());
    }
    use super::*;

    #[test]
    fn updater_tmp_dir_sits_next_to_the_app_bundle_not_inside_it() {
        let exe = Path::new(
            "/Volumes/External Drive/IINTS-AF Research Workbench.app/Contents/MacOS/iints-af-tauri",
        );
        assert_eq!(
            updater_tmp_dir_for_exe(exe),
            Some(PathBuf::from(
                "/Volumes/External Drive/.iints-af-update-tmp"
            ))
        );
    }

    #[test]
    fn updater_tmp_dir_is_none_outside_a_macos_app_bundle() {
        // A plain `cargo run`/`cargo build` binary, or any Windows/Linux install.
        let exe = Path::new("/Users/dev/project/target/debug/iints-af-tauri");
        assert_eq!(updater_tmp_dir_for_exe(exe), None);

        let windows_exe =
            Path::new(r"C:\Program Files\IINTS-AF Research Workbench\iints-af-tauri.exe");
        assert_eq!(updater_tmp_dir_for_exe(windows_exe), None);
    }

    #[test]
    fn evidence_urls_require_an_exact_allowlisted_https_host() {
        assert!(validate_external_url("https://alphafold.ebi.ac.uk/entry/P01308").is_ok());
        assert!(validate_external_url("https://libroadrunner.readthedocs.io/en/latest/").is_ok());
        assert!(validate_external_url("https://models.physiomeproject.org/cellml").is_ok());
        assert!(validate_external_url("https://www.bindingdb.org/rwd/bind/index.jsp").is_ok());
        assert!(validate_external_url("https://www.researchobject.org/ro-crate/").is_ok());
        assert!(validate_external_url("https://sed-ml.org/").is_ok());
        assert!(validate_external_url("https://iints.org/").is_ok());
        assert!(validate_external_url("http://alphafold.ebi.ac.uk/entry/P01308").is_err());
        assert!(validate_external_url("https://alphafold.ebi.ac.uk.example.com/").is_err());
        assert!(validate_external_url("https://user@alphafold.ebi.ac.uk/").is_err());
    }

    #[test]
    fn molecule_pae_targets_are_explicitly_allowlisted() {
        assert!(is_allowed_molecule_target("insulin-mutation"));
        assert!(is_allowed_molecule_target("glucagon-receptor"));
        assert!(!is_allowed_molecule_target("all"));
        assert!(!is_allowed_molecule_target("../private"));
    }

    #[test]
    fn desktop_app_info_uses_the_stable_tauri_release_channel() {
        let info = desktop_app_info();
        assert_eq!(info["app_version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(
            info["release_url"],
            "https://github.com/python35/IINTS-SDK/releases/tag/tauri-beta-latest"
        );
    }

    #[test]
    fn managed_python_engine_stays_inside_the_user_home() {
        let root = managed_python_engine_root_for(Path::new("/home/researcher"));
        assert_eq!(root, Path::new("/home/researcher/.iints-af/python-engine"));
        let executable = managed_python_engine_path_for(&root);
        if cfg!(windows) {
            assert!(executable.ends_with(Path::new("Scripts/python.exe")));
        } else {
            assert!(executable.ends_with(Path::new("bin/python")));
        }
    }

    #[test]
    fn posix_update_arguments_are_shell_quoted() {
        assert_eq!(quote_posix_arg("python3"), "python3");
        assert_eq!(quote_posix_arg("/tmp/IINTS Python"), "'/tmp/IINTS Python'");
        assert_eq!(
            quote_posix_arg("value'; echo unsafe"),
            "'value'\"'\"'; echo unsafe'"
        );
    }

    #[test]
    fn windows_update_arguments_quote_shell_metacharacters() {
        assert_eq!(quote_cmd_arg("python.exe"), "python.exe");
        assert_eq!(
            quote_cmd_arg(r"C:\Program Files\Python\python.exe"),
            r#""C:\Program Files\Python\python.exe""#
        );
        assert_eq!(quote_cmd_arg("package&command"), r#""package&command""#);
    }

    #[test]
    fn bridge_timeouts_keep_health_checks_short_and_research_runs_long() {
        assert_eq!(
            python_bridge_timeout(&["status".to_string()]),
            Duration::from_secs(20)
        );
        assert_eq!(
            python_bridge_timeout(&["ai-ask".to_string()]),
            Duration::from_secs(1_200)
        );
        assert_eq!(
            python_bridge_timeout(&["run".to_string()]),
            Duration::from_secs(1_800)
        );
        assert_eq!(
            python_bridge_timeout(&["forecasting-status".to_string()]),
            Duration::from_secs(20)
        );
        assert_eq!(
            python_bridge_timeout(&["forecasting-train-study".to_string()]),
            Duration::from_secs(1_800)
        );
    }

    #[test]
    fn forecasting_dataset_kinds_are_explicitly_allowlisted() {
        assert_eq!(
            validate_forecasting_dataset_kind("ohiot1dm").unwrap(),
            "ohiot1dm"
        );
        assert_eq!(
            validate_forecasting_dataset_kind("IINTS_VIRTUAL").unwrap(),
            "iints_virtual"
        );
        assert!(validate_forecasting_dataset_kind("unknown_source").is_err());
    }

    #[test]
    fn native_mcu_int8_fan_enforces_safety_noncrossing_and_pisa_fault_damping() {
        let euglycemic = vec![
            122.0, 123.0, 124.0, 123.0, 122.0, 121.0, 122.0, 123.0, 122.0, 121.0, 122.0, 121.0,
        ];
        let payload = predict_mcu_int8_fan(McuInt8FanRequest {
            values: euglycemic.clone(),
            perturbation: Some("compression_pisa".to_string()),
            severity: Some(40.0),
            basal_u_hr: Some(0.85),
            bolus_u: Some(0.0),
            bolus_minutes_ago: Some(25),
            meal_carbs_g: Some(20.0),
            meal_minutes_ago: Some(35),
            minute_of_day: Some(180),
        })
        .expect("native MCU INT8 fan should succeed");

        assert_eq!(payload["clinical_use"], false);
        assert_eq!(payload["medical_device"], false);
        assert_eq!(payload["engine"], "rust_nostd_int8_native");
        assert!(payload["pkpd_origin_state"]["cob_grams"].as_f64().unwrap() > 5.0);

        let models = payload["models"].as_array().expect("models array");
        assert_eq!(models.len(), 4);
        let phys_hyb = &models[0];
        let micro_fkd = &models[1];
        let nano_fkd = &models[2];
        let micro_std = &models[3];
        assert_eq!(phys_hyb["rom_bytes"], 3196);
        assert_eq!(micro_fkd["rom_bytes"], 1964);
        assert_eq!(nano_fkd["rom_bytes"], 1216);
        assert!(payload["physics_gate"]["gate"].as_f64().unwrap() > 0.85);
        assert_eq!(payload["physics_gate"]["fault_branch_executed"], true);

        for m in models {
            let qs = m["perturbed_quantiles_mgdl"].as_array().unwrap();
            assert_eq!(qs.len(), 4);
            for q_row in qs {
                let q05 = q_row[0].as_f64().unwrap();
                let q50 = q_row[1].as_f64().unwrap();
                let q95 = q_row[2].as_f64().unwrap();
                assert!(q05 < q50 && q50 < q95);
            }
        }

        // Under a -40 mg/dL PISA compression artifact without insulin surge, the fault-hardened
        // Micro-C12 INT8 model must damp phantom downward shift far better than Standard INT8!
        let shift_fkd_30 = micro_fkd["delta_median_mgdl"][1].as_f64().unwrap().abs();
        let shift_std_30 = micro_std["delta_median_mgdl"][1].as_f64().unwrap().abs();
        assert!(
            shift_fkd_30 + 8.0 < shift_std_30,
            "Expected Fault-Hardened INT8 shift ({shift_fkd_30:.2}) << Standard INT8 shift ({shift_std_30:.2})"
        );
    }
}
