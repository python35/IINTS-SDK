# Workflow Hub (How-To Guides)

Task-oriented guides for running experiments, validating data, reviewing results with local AI, packaging academic evidence, and bench-testing hardware. Every workflow separates **input, deterministic execution, output artifacts, and review rules**.

## Core Research Guides

<div class="doc-dir">
  <a class="doc-dir__item" href="../GETTING_STARTED/">
    <span class="doc-dir__title">Run a Controlled Simulation</span>
    <span class="doc-dir__desc">Compare candidate algorithms across explicit virtual patients, meal scenarios, and random seeds.</span>
  </a>
  <a class="doc-dir__item" href="../STUDY_ANALYSIS/">
    <span class="doc-dir__title">Aggregate &amp; Compare Studies</span>
    <span class="doc-dir__desc">Index multiple immutable run bundles into study-level tables without losing provenance.</span>
  </a>
  <a class="doc-dir__item" href="../MDMP_QUICKSTART/">
    <span class="doc-dir__title">Certify Data with MDMP</span>
    <span class="doc-dir__desc">Check CSV schema, units, and completeness against signed data contracts.</span>
  </a>
  <a class="doc-dir__item" href="../AI_ASSISTANT/">
    <span class="doc-dir__title">Review Runs with Local AI (MedGemma 2 / Ollama)</span>
    <span class="doc-dir__desc">Generate advisory explanations protected by numeric-grounding and policy filters.</span>
  </a>
  <a class="doc-dir__item" href="../ACADEMIC_RESEARCH_WORKBENCH/">
    <span class="doc-dir__title">Export FAIR RO-Crate &amp; Evidence Bundles</span>
    <span class="doc-dir__desc">Package SHA-256 checksums, RO-Crate metadata, source snapshots, and audit checklists.</span>
  </a>
  <a class="doc-dir__item" href="../HARDWARE/">
    <span class="doc-dir__title">Run Hardware &amp; Edge Workflows</span>
    <span class="doc-dir__desc">Offload training to NVIDIA Jetson Orin Nano or bench-test on Raspberry Pi, Pico, UNO Q, and FPGA.</span>
  </a>
</div>

## Choose By Question

| Research question | Start here | Primary outputs | Review rule |
| --- | --- | --- | --- |
| How does a candidate algorithm behave on a controlled scenario? | [Complete First Workflow](GETTING_STARTED.md) | `results.csv`, `report.pdf`, `run_manifest.json` | Confirm patient settings and raw trace before citing summary metrics. |
| Does a CSV satisfy an explicit schema and data-quality contract? | [MDMP Quickstart](MDMP_QUICKSTART.md) | Signed certificate JSON, grade report, public key | Certification audits data-contract checks, not clinical safety. |
| Can a local LLM summarize or challenge a completed run? | [AI Assistant &amp; MedGemma](AI_ASSISTANT.md) | Filtered `local_ai_review.md` and JSON | Verify every number against deterministic SDK metrics; see [AI Safety Gates](LOCAL_AI_SAFETY_GATES.md). |
| How accurately does a model forecast glucose across cohorts? | [Glucose Forecast Model](GLUCOSE_MODEL.md) | Split manifest, horizon RMSE, hypo metrics, model card | Enforce subject-separated splits and report physiological violations. |
| Does an independent SBML, CellML, COPASI, or FMU model agree? | [Cross-Scale Reference Labs](CROSS_SCALE_REFERENCE_LABS.md) | Hash manifest, independent CSV, review report | Keep external units and assumptions separate; never execute untrusted FMUs. |
| How can another reviewer reproduce one completed run? | [Academic Research Workbench](ACADEMIC_RESEARCH_WORKBENCH.md) | `ro-crate-metadata.json`, SHA-256 hashes, audit | Resolve open audit flags and licence checks before publication. |
| How do I run the exact same workflows visually? | [Desktop App (0.2.17)](DESKTOP_APP.md) | Standard SDK run bundles | Preserve the output directory and seed for command-level equivalence. |
| How does the firmware or forecaster behave on edge hardware? | [Hardware Hub](HARDWARE.md) | Diagnostics, latency timings, transport logs | Bench-only operation; document hardware revision, firmware, and transport. |

## Quick Command Map

```bash
iints demo quick --seed 42 --output-dir results/demo
iints run --dry-run --preset baseline_t1d
iints validation-profiles
iints data certify --help
iints ai local-check
iints run-study --help
iints evidence build --help
iints research academic-bundle --help
iints research mechanistic inspect --help
iints edge doctor
```

For full flags and syntax, see [CLI Cheatsheet](CLI_CHEATSHEET.md) or [Complete Command Reference](COMMAND_REFERENCE.md).
