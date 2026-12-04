"""Unit & Safety Verification Tests for LocalMedGemmaClient and Leak-Free IINTS-Evolve (AlphaEvolve)."""

from __future__ import annotations

from pathlib import Path
import pytest
from typer.testing import CliRunner

from iints.cli.cli import app
from iints.research.alpha_evolve import (
    CandidateSafetyError,
    IINTSEvolveRunner,
    MAPElitesIslandDatabase,
    OllamaEvolveMutator,
    ParametricASTMutator,
    SEED_FAULT_GATE_PROGRAM,
    VaultQuarantineError,
    apply_evolve_mutation,
    build_sensor_fault_gate_evolution_task,
    enforce_vault_quarantine,
    verify_candidate_ast_safety,
)
from iints.research.medgemma_bridge import (
    LocalMedGemmaClient,
    _extract_first_json_object,
    verify_numerical_grounding,
)


def test_vault_quarantine_blocks_all_external_clinical_cohorts() -> None:
    enforce_vault_quarantine(["synthetic_hovorka_dev", "ohio_t1dm_val_tune"])
    for forbidden in ("azt1d", "D:/AI/data/pedap_2025", "mtos_t1d", "t1d_uom", "aide_t1d", "hupa_ucm", "shanghai_t1dm"):
        with pytest.raises(VaultQuarantineError, match="quarantine violation"):
            enforce_vault_quarantine(["synthetic_dev", forbidden])


def test_ast_sandbox_blocks_imports_io_and_hidden_oracle() -> None:
    verify_candidate_ast_safety(SEED_FAULT_GATE_PROGRAM)
    for malicious_line in (
        "import os\n",
        "import subprocess\n",
        "x = open('secret.txt')\n",
        "y = eval('1+1')\n",
        "z = data.patient_state['Q1']\n",
        "w = arr.__class__.__bases__\n",
        "q = np.load('weights.npy')\n",
        "q = np.loadtxt('data.csv')\n",
        "q = np.memmap('dump.bin')\n",
        "q = np.random.rand(len(g))\n",
        "while True:\n        pass\n",
        "try:\n        x = 1\n    except Exception:\n        x = 0\n",
        "f = lambda v: v + 1\n",
        "def helper(v):\n        return v\n",
        "r = compute_evolved_fault_gate(X_std)\n",
    ):
        bad = apply_evolve_mutation(SEED_FAULT_GATE_PROGRAM, f"```python\n    {malicious_line}    gate = np.zeros(len(g))\n```")
        with pytest.raises(CandidateSafetyError):
            verify_candidate_ast_safety(bad)

    # AST node-count bomb check
    huge_expr = " + ".join(["g[:, 0]"] * 350)
    bomb_code = apply_evolve_mutation(SEED_FAULT_GATE_PROGRAM, f"```python\n    gate = np.clip({huge_expr}, 0.0, 1.0)\n```")
    with pytest.raises(CandidateSafetyError, match="complexity"):
        verify_candidate_ast_safety(bomb_code)


def test_stage0_blocks_inplace_input_corruption_and_preserves_buffers() -> None:
    seed_code, _, cascade = build_sensor_fault_gate_evolution_task(seed=20261203)
    corruptor = apply_evolve_mutation(
        seed_code,
        "```python\n    X_std[:, :, 0] = 0.0\n    gate = np.zeros(len(g))\n```",
    )
    res = cascade.evaluate(corruptor)
    assert res.passed is False
    assert res.stage_reached == 0
    assert "read-only" in (res.failure_reason or "")
    # Subsequent valid evaluation must still produce exact baseline fitness
    ok_res = cascade.evaluate(seed_code)
    assert ok_res.passed is True


def test_medgemma_json_extractor_handles_trailing_braces_and_url_credentials() -> None:
    with pytest.raises(ValueError, match="credentials"):
        LocalMedGemmaClient(base_url="http://admin:secret@127.0.0.1:11434")

    messy = 'Analysis complete:\n{"carbs_g": 42.5, "protein_g": 11.0} (physiological clamp {0, 400} active)'
    parsed = _extract_first_json_object(messy)
    assert parsed["carbs_g"] == 42.5
    assert parsed["protein_g"] == 11.0


def test_strict_medgemma2_only_blocks_gemma4_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Strict MedGemma 2 policy"):
        LocalMedGemmaClient(model="gemma4:12b")
    with pytest.raises(ValueError, match="Strict MedGemma 2 policy"):
        OllamaEvolveMutator(model="gemma4:12b")

    client = LocalMedGemmaClient()
    monkeypatch.setattr(client, "list_installed_models", lambda: ["gemma4:12b", "ministral-3:8b"])
    with pytest.raises(RuntimeError, match="Fallback naar gemma4:12b is uitgeschakeld"):
        client.resolve_model()

    monkeypatch.setattr(client, "list_installed_models", lambda: ["gemma4:12b", "medgemma2:latest"])
    assert client.resolve_model() == "medgemma2:latest"


def test_evolved_v3_gate_mode_catches_single_step_pisa_onset_faster_than_v2() -> None:
    from iints.forecasting.models.bundled_mcu_v2_weights import load_bundled_v2_physics_gated_forecaster
    from iints.forecasting.models.tdd_adaptive_v2 import HypoPreservingPhysicsGatedV2
    import numpy as np

    _, g_v2, _ = load_bundled_v2_physics_gated_forecaster()
    g_v3 = HypoPreservingPhysicsGatedV2(
        g_v2.clean_specialist,
        g_v2.fault_specialist,
        g_v2.clean_cqr_lo,
        g_v2.clean_cqr_hi,
        g_v2.fault_cqr_lo,
        g_v2.fault_cqr_hi,
        gate_mode="evolved_v3",
    )
    # Single-step -16 mg/dL compression cliff out of flat 118 mg/dL euglycemia with low IOB
    x = np.zeros((1, 12, 7), dtype=np.float64)
    x[0, :11, 0] = 118.0
    x[0, 11, 0] = 102.0
    gate2 = float(g_v2.compute_gate_standardized(x)["gate"][0])
    gate3 = float(g_v3.compute_gate_standardized(x)["gate"][0])
    assert gate2 < 0.10
    assert gate3 >= 0.50


def test_whitebox_evolved_regime_fusion_brakes_on_falling_glucose() -> None:
    from iints.api.base_algorithm import AlgorithmInput
    from iints.core.algorithms.whitebox_aid_pump import WhiteBoxAIDPumpAlgorithm

    base_alg = WhiteBoxAIDPumpAlgorithm({"control_law": "unified", "evolved_regime_fusion": False})
    evol_alg = WhiteBoxAIDPumpAlgorithm({"control_law": "unified", "evolved_regime_fusion": True})

    # Prime 2 steps demonstrating falling glucose (135 -> 124 mg/dL over 5 min => vel < -1.0 mg/dL/min)
    for t_m, g_v in [(0.0, 135.0), (5.0, 124.0)]:
        r_b = base_alg.predict_insulin(AlgorithmInput(current_glucose=g_v, time_step=5.0, current_time=t_m))
        r_e = evol_alg.predict_insulin(AlgorithmInput(current_glucose=g_v, time_step=5.0, current_time=t_m))
    assert r_e["total_insulin_delivered"] <= r_b["total_insulin_delivered"]


def test_search_replace_diff_mutates_only_inside_evolve_block() -> None:
    diff = """<<<<<<< SEARCH
    s_pisa = np.clip((pisa_raw - 19.50) / 15.0, 0.0, 1.0)
=======
    s_pisa = np.clip((pisa_raw - 16.25) / 13.5, 0.0, 1.0)
>>>>>>> REPLACE"""
    mutated = apply_evolve_mutation(SEED_FAULT_GATE_PROGRAM, diff)
    assert "16.25" in mutated
    assert "def compute_evolved_fault_gate(X_std: np.ndarray)" in mutated
    assert "return np.clip(np.nan_to_num(gate" in mutated


def test_uneven_and_truncated_llm_code_fence_normalizes_cleanly() -> None:
    # Simulates LLM output with unclosed ```python fence and line-0 stripped indentation
    raw_llm = (
        "Here is the improved block:\n```python\n"
        "dg_tail = np.abs(np.diff(g[:, L - 4 :], axis=1))\n"
        "    s_flat = np.where(np.max(dg_tail, axis=1) < 1e-4, 1.0, 0.0)\n"
        "    gate = np.clip(s_flat, 0.0, 1.0)\n"
    )
    mutated = apply_evolve_mutation(SEED_FAULT_GATE_PROGRAM, raw_llm)
    verify_candidate_ast_safety(mutated)


def test_medgemma_client_rejects_remote_non_loopback_hosts_and_checks_grounding() -> None:
    with pytest.raises(ValueError, match="loopback"):
        LocalMedGemmaClient(base_url="https://api.external-cloud.example.com")

    client_ok = LocalMedGemmaClient(base_url="http://127.0.0.1:11434")
    assert client_ok.clinical_use is False
    assert client_ok.allowed_in_realtime_dosing_loop is False

    metrics = {"tir_pct": 81.55, "tbr_pct": 0.0, "mae_30m": 14.75}
    assert verify_numerical_grounding("TIR bedroeg 81,55% met 0,0% TBR (<70 mg/dL) en MAE 14,75 mg/dL.", metrics) == []
    hallucinated = verify_numerical_grounding("TIR bedroeg 94.2% met MAE 8.31 mg/dL.", metrics)
    assert 94.2 in hallucinated and 8.31 in hallucinated


def test_iints_evolve_discovers_higher_fitness_fault_gate_and_cli_works(tmp_path: Path) -> None:
    seed_code, task_desc, cascade = build_sensor_fault_gate_evolution_task(seed=20261203)
    db = MAPElitesIslandDatabase(num_islands=2, grid_bins=(5, 5), seed=20261203)
    mut = ParametricASTMutator(seed=20261203)
    runner = IINTSEvolveRunner(
        seed_code=seed_code,
        task_description=task_desc,
        cascade=cascade,
        database=db,
        mutator=mut,
        migration_interval=2,
    )
    summary = runner.run(generations=6, candidates_per_island=3)
    assert summary["vault_quarantine_enforced"] is True
    assert summary["best_fitness"] > summary["seed_fitness"]
    assert summary["cascade_stage_counts"]["passed_stage0"] >= 10

    cli = CliRunner()
    out_dir = tmp_path / "cli_evolve"
    res = cli.invoke(app, ["lab", "alpha-evolve", "--generations", "3", "--out-dir", str(out_dir)])
    assert res.exit_code == 0, res.stdout
    assert (out_dir / "best_evolved_gate.py").is_file()
