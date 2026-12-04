"""Live Local Gemma 4 / MedGemma 2 (Intel Arc 140T Vulkan GPU) + Leak-Free IINTS-Evolve Demo.

Executes against the local loopback Ollama server (`http://127.0.0.1:11434`, backed by `D:\\AI\\Ollama-models`):
1. Offline clinical device-issue triage, dietary macronutrient parsing, and numerically grounded audit
   via `LocalMedGemmaClient` (prefers `medgemma2` when present, falling back to `gemma4:12b`).
2. Live multi-island `IINTSEvolveRunner` (`AlphaEvolve` architecture: `OllamaEvolveMutator` + `ParametricASTMutator`
   + 3-stage `EvaluationCascade` + `MAPElitesIslandDatabase` + strict `dev`-vs-`vault` quarantine).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from iints.research.alpha_evolve import (  # noqa: E402
    HybridEnsembleMutator,
    IINTSEvolveRunner,
    MAPElitesIslandDatabase,
    OllamaEvolveMutator,
    ParametricASTMutator,
    build_sensor_fault_gate_evolution_task,
)
from iints.research.medgemma_bridge import LocalMedGemmaClient  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "alpha_evolve_and_medgemma_validation"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    client = LocalMedGemmaClient(base_url="http://127.0.0.1:11434", timeout_seconds=180.0)
    installed = client.list_installed_models()
    chosen_model = client.resolve_model()
    print(f"[OLLAMA LIVE] Installed models on D:\\AI\\Ollama-models: {installed}", flush=True)
    print(f"[OLLAMA LIVE] Active model (Vulkan Arc 140T GPU): {chosen_model}", flush=True)

    # 1. Live clinical device-issue triage (modeled on real PEDAP/AIDE device logs)
    print("[1/4] Running live device-issue triage...", flush=True)
    triage_occlusion = client.triage_device_issue_note(
        "Infusion set failure: 3:00 pm caregiver reported persistent BG > 360 mg/dL, ketones 0.6 mmol/L, "
        "and kinked cannula upon removing infusion set."
    )
    triage_pisa = client.triage_device_issue_note(
        "Dexcom G6 sudden drop from 118 mg/dL to 52 mg/dL at 02:20 AM while sleeping on right arm; "
        "fingerstick BGM was 114 mg/dL and CGM recovered within 15 minutes of rolling over."
    )

    # 2. Live dietary macronutrient curation
    print("[2/4] Running live structured meal macronutrient extraction...", flush=True)
    meal_est = client.extract_structured_meal_log(
        "2 slices wholemeal toast with peanut butter and 200ml fresh orange juice"
    )

    # 3. Live numerically grounded research audit
    print("[3/4] Running live numerically grounded research audit...", flush=True)
    verified_metrics = {
        "cohorts_evaluated": 8,
        "total_patients": 214,
        "pedap_toddlers_n": 66,
        "pedap_mae30_mgdl": 21.68,
        "mtos_mae30_mgdl": 14.75,
        "riccati_mpc_tir_pct": 77.43,
        "riccati_mpc_tbr_pct": 0.0,
    }
    grounded_audit = client.audit_episode_with_medgemma(verified_metrics)

    # 4. Live AlphaEvolve (`IINTSEvolveRunner`) powered by local Ollama (`gemma4:12b` / `medgemma2`) + AST
    print(f"[4/4] Running live IINTS-Evolve (AlphaEvolve) with {chosen_model} + MAP-Elites...", flush=True)
    seed_code, task_desc, cascade = build_sensor_fault_gate_evolution_task(seed=20261203)
    db = MAPElitesIslandDatabase(num_islands=2, grid_bins=(5, 5), seed=20261203)
    ollama_mut = OllamaEvolveMutator(model=chosen_model, temperature=0.55, timeout_seconds=180.0)
    ast_mut = ParametricASTMutator(seed=20261203)
    ensemble_mut = HybridEnsembleMutator(ollama_mut, ast_mut, llm_prob=0.5)

    runner = IINTSEvolveRunner(
        seed_code=seed_code,
        task_description=task_desc,
        cascade=cascade,
        database=db,
        mutator=ensemble_mut,
        migration_interval=2,
    )
    # 4 generations x 2 islands x 2 candidates = 16 candidate evaluations (~8 live LLM proposals + ~8 AST proposals)
    evolve_summary = runner.run(generations=4, candidates_per_island=2)

    best_code = evolve_summary["best_program"]["code"]
    (OUT_DIR / "best_evolved_fault_gate.py").write_text(best_code, encoding="utf-8")

    report = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "clinical_use": False,
        "medical_device": False,
        "ollama_storage_root": r"D:\AI\Ollama-models",
        "gpu_acceleration": "Intel(R) Arc(TM) 140T GPU (32GB) via Vulkan (OLLAMA_IGPU_ENABLE=1)",
        "installed_ollama_models": installed,
        "active_model_used": chosen_model,
        "medgemma2_pull_helper_script": r"D:\AI\start_ollama_arc_gpu_and_pull_medgemma2.ps1",
        "live_clinical_curation_results": {
            "triage_occlusion": triage_occlusion.to_dict(),
            "triage_pisa": triage_pisa.to_dict(),
            "meal_macronutrient_estimate": meal_est.to_dict(),
            "grounded_episode_audit": grounded_audit.to_dict(),
        },
        "alpha_evolve_summary": evolve_summary,
    }
    raw_bytes = json.dumps(report, indent=2).encode("utf-8")
    (OUT_DIR / "live_evolve_and_gemma_report.json").write_bytes(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    (OUT_DIR / "live_evolve_and_gemma_report.json.sha256").write_text(
        f"{sha}  live_evolve_and_gemma_report.json\n", encoding="utf-8"
    )
    print(
        f"[DONE] Live Gemma + AlphaEvolve finished in {report['elapsed_seconds']}s | "
        f"seed_fitness={evolve_summary['seed_fitness']:.4f} -> best_fitness={evolve_summary['best_fitness']:.4f} "
        f"(gain={evolve_summary['fitness_gain']:+.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
