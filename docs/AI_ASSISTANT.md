# Local AI Assistant & MedGemma 2

Use local language models via **Ollama** to explain completed simulations, highlight unusual glucose patterns, and draft structured run briefings — entirely offline and without ever giving an AI model numerical or dosing authority.

<div class="doc-notice">
  <strong>Research &amp; safety boundary:</strong> Local AI output is strictly advisory commentary. It is <strong>not a medical device</strong>, cannot authorize insulin dosing, and is blocked unless deterministic SDK outputs and MDMP verification succeed first.
</div>

## How Deterministic Grounding Works

IINTS-AF keeps numerical truth and language generation strictly separate:

1. **Python SDK computes every metric** (`results.csv`, Consensus 5-Band TIR, Klonoff GRI Zone A–E, Kovatchev LBGI/HBGI, safety events).
2. **MDMP Guard verifies provenance** (for CLI commands, the signed `.mdmp` artifact must pass minimum-grade verification).
3. **Local Ollama runs offline** on `http://127.0.0.1:11434` (remote hosts are blocked unless `IINTS_ALLOW_REMOTE_OLLAMA=1` is explicitly set).
4. **Numeric-claim & policy filter audits the output** before display — lines containing ungrounded quantities or treatment-adjustment advice are stripped, and a hard-coded research-only notice is always attached.

See [AI Safety Gates](LOCAL_AI_SAFETY_GATES.md) for the exact filter rules.

## Two Ways to Use Local AI

| Interface | Best for | Output |
| --- | --- | --- |
| **Research Workbench `0.2.17`** (*Results & insights → Visual Digest* & *Local AI review*) | Interactive 5-Band TIR / GRI briefing with clickable event keyframes and 100% numeric grounding audit | On-screen visual digest + optional `local_ai_review.md` |
| **CLI (`iints ai ...`)** | Scripted reviews of completed runs, CareLink workspaces, and Raspberry Pi digital-patient sessions | `explain`, `trends`, `anomalies`, `report`, `review` markdown & JSON |

## Supported Local Models (Ollama)

| Model | Role | Recommended RAM | Recommended GPU VRAM | Approx. Size |
| --- | --- | ---: | ---: | ---: |
| `medgemma` *(MedGemma 2 via Ollama)* | Biomedical &amp; glycemic pattern briefings in the Workbench | 16–24 GB | 6–10 GB | ~3–6 GB |
| `ministral-3:3b` | Fast CPU-friendly / laptop CLI reviews | 16 GB | 6 GB | ~3 GB |
| `ministral-3:8b` *(CLI default)* | Balanced desktop &amp; workstation reviews | 24 GB | 10 GB | ~6 GB |
| `ministral-3:14b` | High-end workstation reviews | 32 GB | 16 GB | ~10 GB |

Convenience aliases (`ministral`, `ministral-3`, `ministral-8b`) resolve automatically to the installed local tag. Run `iints ai models` to see the live hardware recommendation table and Mistral cloud migration map (see [Mistral Model Migration](MISTRAL_MODEL_MIGRATION.md)).

## Quick Setup (5 Minutes)

### 1. Install Ollama

=== "macOS / Linux"

    ```bash
    curl -fsSL https://ollama.com/install.sh | sh
    ollama -v
    ```

=== "Windows"

    Download and run the official installer from [ollama.com](https://ollama.com/), then reopen your terminal and check `ollama -v`.

Start the local daemon if it is not already running as a background service:

```bash
ollama serve
```

### 2. Pull a Local Model

```bash
# Balanced CLI default (requires Ollama >= 0.13.1 for ministral-3)
ollama pull ministral-3:8b

# Lightweight laptop / CPU alternative
ollama pull ministral-3:3b
```

If you use a local **MedGemma 2** GGUF/Ollama tag in Research Workbench, select its exact installed Ollama tag under **Settings → Default Ollama model** or in **Local AI review**.

### 3. Verify the Full Chain

```bash
iints ai local-check --model ministral-3:8b
```

`local-check` verifies endpoint reachability (`http://127.0.0.1:11434`), Ollama version compatibility, model presence, and runs a short generation smoke test.

## CLI Workflow

### 1. Prepare a Completed Run Once

```bash
iints ai prepare results/<run_id>
```

This creates bounded JSON payloads (`report_payload.json`, `anomalies_payload.json`, `trends_payload.json`, `step_riskiest.json`, `step_latest.json`) and signs a local `ai/report.signed.mdmp` artifact when the `mdmp` extra is installed.

### 2. Run Explanations & Reviews

```bash
iints ai explain results/<run_id>
iints ai trends results/<run_id>
iints ai anomalies results/<run_id>
iints ai report results/<run_id> --output results/<run_id>/ai/ai_report.md
iints ai review results/<run_id>
```

`iints ai review` writes a structured realism critique (`results/<run_id>/ai/realism_review.md`) covering overall verdict, realistic features, suspicious artifacts, priority fixes, and follow-up validation checks.

Useful flags:

- `--model <tag>` — override the default local model (e.g., `ministral-3:3b`)
- `--ollama-host http://127.0.0.1:11434` — override the local endpoint (or set `OLLAMA_HOST`)
- `--timeout-seconds 180` — allow more time on CPU-only hardware
- `--minimum-grade research_grade` — adjust the MDMP verification floor

### 3. CareLink & Raspberry Pi Digital Patient Reviews

For an imported CareLink CSV:

```bash
iints carelink-workbench \
  --input-csv "/path/to/carelink_export.csv" \
  --output-dir results/personal_carelink

iints ai review results/personal_carelink --model ministral-3:3b
```

For a live Raspberry Pi digital-patient session (`patient_runtime/live_bundle/`):

```bash
iints patient review --workspace patient_runtime --model ministral-3:3b
```

### 4. Direct JSON Payload Mode

```bash
iints ai report results/simulation_run.json \
  --mdmp-cert results/report.signed.mdmp \
  --output results/ai_report.md
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Ollama not reachable | Start `ollama serve` and run `iints ai local-check --model ministral-3:8b`. |
| Model disconnects or times out | Switch to `ministral-3:3b` or pass `--timeout-seconds 180`. |
| Missing `report.signed.mdmp` | Run `iints ai prepare results/<run_id>` first (requires `iints-sdk-python35[mdmp]`). |
| `No such command 'ai'` | A legacy `iints` package is shadowing `iints-sdk-python35`. Run `iints-sdk-doctor`, then `pip uninstall -y iints iints-sdk-python35` and reinstall `iints-sdk-python35[full,mdmp]`. |
| Filtered response looks short | The numeric-claim or policy filter removed ungrounded lines; always rely on the deterministic SDK CSV and PDF metrics. |

Related: [AI Safety Gates](LOCAL_AI_SAFETY_GATES.md) · [AI Red-Team Auditor](AI_RED_TEAM_AUDITOR.md) · [Mistral Model Migration](MISTRAL_MODEL_MIGRATION.md)
