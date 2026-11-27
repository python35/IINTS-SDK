# IINTS Neural Forecasting v1 — Phases 3–5 Synthetic Software & Methodological Benchmark Report

> **Scope & Provenance Qualification (`is_synthetic=True`, `clinical_use=False`):**  
> Because the controlled-access UNC Charlotte **OhioT1DM** XML files (`*-ws-training.xml` / `*-ws-testing.xml`) are not present on this Windows 11 development machine, all experimental numbers in this document were executed on **`dataset="iints_virtual"` (`N = 12` virtual T1D subjects, `seed = 42`, `benchmark_tier="synthetic_software_validation"`)** using real **PyTorch `2.15.0`**, **ONNX `1.23.2` (opset 17)**, and **ONNX Runtime `1.32.0`**.  
> These results validate the neural architectures, multi-seed statistical protocol, CGM fault robustness behavior, and ONNX Runtime numerical parity, **not** human clinical forecasting accuracy or physical NVIDIA Jetson Orin Nano `tegrastats` rail power.

---

## 1. Phase 3–5 Bugs Found & Fixed Prior to Execution

1. **Input Width, Channel & Finite-Target Guards in `GRUGlucosePredictor` & `TCNGlucosePredictor` ([gru.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/models/gru.py), [tcn.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/models/tcn.py)):**
   - Enforced `np.all(np.isfinite(...))` across `X_train`, `y_train`, `X_val`, `y_val`, and `predict(X)` plus strict `_input_length` (`12`) and `_n_channels` (`1`) checks (persisted in checkpoints), preventing silent `NaN` gradients, untrained-weight fallbacks, `AssertionError` crashes on `best_state`, and accidental `[X | y]` target-column width leakage.
2. **Isolated PyTorch RNG & Clipped `mg/dL` SmoothL1 Validation Selection ([gru.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/models/gru.py), [tcn.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/models/tcn.py)):**
   - Replaced global `np.random.seed()` calls with scoped `torch.random.fork_rng()` + local `np.random.default_rng(seed)`, switched optimization to `SmoothL1Loss(beta=0.5)` (Huber loss aligned with MAE), and evaluated early-stopping validation MAE on physiologically clipped `[20, 600] mg/dL` predictions.
   - Replaced dynamic tensor-shape conditionals (`x_raw.shape[1] > 1`) in `_ExportableGRU` / `_ExportableTCN` with static Python booleans, eliminating TorchScript `TracerWarning`s during ONNX opset-17 export.
3. **Ensemble Naming, Provenance & Stratified Tables in `train_and_compare_all_models()` ([trainer.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/training/trainer.py)):**
   - Fixed hardcoded `-5seed-mean` naming to `-{len(seeds)}seed-mean`, recorded `selected_seed`, `active_backend`, and seed mean/SD metrics in `ForecastingModelRegistry`, and exported Holm-Bonferroni paired comparisons (`vs_persistence_paired.csv`, `vs_ridge_paired.csv`) and glycemic-range breakdowns (`all_models_by_glycemic_range.csv`).
4. **Cross-Model Fault Comparison & Differential Degradation in `run_cgm_robustness_benchmark()` ([robustness.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/evaluation/robustness.py)):**
   - Added subject-level paired comparisons (`Candidate - Persistence`) under every sensor fault plus differential degradation $\Delta\Delta\text{MAE} = (\text{MAE}_m^{\text{fault}} - \text{MAE}_m^{\text{clean}}) - (\text{MAE}_{\text{ref}}^{\text{fault}} - \text{MAE}_{\text{ref}}^{\text{clean}})$.
5. **ONNX Opset-17 Verification & Jetson `/predict` HTTP 422 Input Guards ([onnx_export.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/deployment/onnx_export.py), [edge_worker.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/deployment/edge_worker.py)):**
   - Added `onnx.checker.check_model()` validation on exported `.onnx` graphs, stored `prediction_horizon_minutes` (`30`) in `.iints_edge.json`, enforced strict input shape/finiteness in `EdgeInferenceArtifact.predict_batch()`, added optional `idle_power_mw` dynamic energy subtraction, and hardened `/predict` to return `HTTP 422` on mismatched window length, mismatched forecast horizon, or out-of-bounds glucose (`<20` or `>600 mg/dL`).

---

## 2. Phase 3 — PyTorch GRU-32 & Causal TCN-16 vs Baselines (`iints_virtual`, `N = 12`, `12,396` Test Windows)

### 2.1 Clean Held-Out Test Set Performance (`55.0 min` 12-Sample History $\to +30.0\text{ min}$ Horizon)

| Model ID | Active Backend | Synthetic | Test Windows | Pooled MAE (mg/dL) | Pooled RMSE (mg/dL) | MedAE (mg/dL) | Clarke A+B (%) | Subject Mean ± SD MAE |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `iints-tcn-glucose-v1-5seed-mean` | `torch:cpu` (5-seed mean) | `True` | `12,396` | **`10.035`** | **`15.313`** | **`6.778`** | `99.903%` | `10.035 ± 0.380` |
| `iints-tcn-glucose-v1` | `torch:cpu` (best val seed `89`) | `True` | `12,396` | **`10.039`** | `15.370` | `6.800` | **`99.935%`** | `10.039 ± 0.344` |
| `iints-gru-glucose-v1-5seed-mean` | `torch:cpu` (5-seed mean) | `True` | `12,396` | `10.082` | `15.326` | `6.861` | `99.879%` | `10.082 ± 0.392` |
| `iints-gru-glucose-v1` | `torch:cpu` (best val seed `42`) | `True` | `12,396` | `10.115` | `15.365` | `6.923` | `99.887%` | `10.115 ± 0.369` |
| `iints-ridge-glucose-v1` | Closed-form L2 (`alpha=50`) | `True` | `12,396` | `12.466` | `17.293` | `9.301` | `99.750%` | `12.466 ± 0.479` |
| `iints-persistence-glucose-v1` | Zero-parameter floor | `True` | `12,396` | `15.913` | `22.160` | `11.100` | `99.693%` | `15.913 ± 0.398` |

- **Paired Subject-Level Gains (`N = 12` virtual subjects, exact two-sided Wilcoxon + Holm-Bonferroni):**
  - `TCN-16` vs `Persistence`: `Mean ΔMAE = -5.874 mg/dL` (`95% CI [-6.121, -5.616]`, `12/12` improved, `p_holm = 0.002`).
  - `GRU-32` vs `Persistence`: `Mean ΔMAE = -5.798 mg/dL` (`95% CI [-6.040, -5.536]`, `12/12` improved, `p_holm = 0.002`).
  - `TCN-16` vs `Ridge`: `Mean ΔMAE = -2.427 mg/dL` (`95% CI [-2.775, -2.068]`, `12/12` improved, `p_holm = 0.002`).
  - `GRU-32` vs `Ridge`: `Mean ΔMAE = -2.351 mg/dL` (`95% CI [-2.681, -2.002]`, `12/12` improved, `p_holm = 0.002`).
- **5-Seed Initialization Stability (`seeds = [11, 23, 42, 67, 89]`):**
  - `GRU-32` test MAE range: `10.112 – 10.123 mg/dL` (`SD = 0.004 mg/dL`).
  - `TCN-16` test MAE range: `10.039 – 10.124 mg/dL` (`SD = 0.028 mg/dL`).

### 2.2 Resolution of Linear Hypoglycemia Shrinkage Bias (`< 70 mg/dL`)

| Model | Hypo (`< 70 mg/dL`, `n=30`) MAE / MedAE | Target (`70–180 mg/dL`, `n=9,042`) MAE / MedAE | Hyper (`> 180 mg/dL`, `n=3,324`) MAE / MedAE |
| --- | ---: | ---: | ---: |
| `Persistence` | `8.387` / `8.250` | `11.907` / `8.700` | `26.879` / `22.000` |
| `Ridge` | `18.144` / `17.816` *(mean-reversion bias)* | `10.848` / `8.794` | `16.816` / `10.888` |
| **`GRU-32`** | **`9.314` / `8.008`** | **`8.829` / `6.420`** | **`13.621` / `8.508`** |
| **`Causal TCN-16`** | **`8.699` / `6.967`** | **`8.845` / `6.352`** | **`13.302` / `8.406`** |

Unlike global linear `Ridge` (which pulls low glucose upward toward the `153.5 mg/dL` mean), delta-anchored `GRU-32` and `Causal TCN-16` cut hypoglycemia MAE by **more than 50%** relative to `Ridge` (`18.14 -> 8.70 mg/dL`) while achieving lower median error than `Persistence` across all three glycemic strata.

---

## 3. Phase 4 — Systematic CGM Robustness Findings (`10` Perturbation Regimes)

Evaluating all trained checkpoints against **unperturbed reference truth `y_true`** revealed three distinct physical regimes:

1. **Sensor Delay (`5, 10, 15 min` lag):** `Causal TCN-16` and `GRU-32` **increase** their advantage over `Persistence` (`mean_delta_mae_vs_ref = -6.25` to `-6.45 mg/dL`, `12/12` subjects, differential degradation `-0.37` to `-0.58 mg/dL`) because delayed trajectories preserve local velocity/curvature features, allowing neural trend extrapolation to compensate partially for sensor lag.
2. **Signal Dropout + LOCF (`5, 15, 30 min` missing up to $t$):** Both `GRU-32` (`23.89 mg/dL`) and `TCN-16` (`24.05 mg/dL`) remain significantly more accurate than `Persistence` (`27.57 mg/dL`, `12/12` subjects improved even at `30 min` dropout, `p_holm = 0.015`) and `Ridge` (`26.06 mg/dL`), though their lead narrows from `-5.87` (`clean`) to `-3.52 mg/dL` (`30m` dropout) because LOCF flattens recent step differences (`z_diff = 0`).
3. **Colored Sensor Noise (`5, 10, 15 mg/dL` AR(1) SD):**
   - At `+5` and `+10 mg/dL` added noise, `GRU-32` (`-2.21 mg/dL`, `12/12`, `p_holm = 0.015`) and `TCN-16` (`-1.90 mg/dL`, `12/12`, `p_holm = 0.015`) continue to outperform `Persistence`, whereas `Ridge` loses statistical significance at `+10 mg/dL` (`-0.12 mg/dL`, `6/12` subjects, `p_holm = 0.519`).
   - At extreme `+15 mg/dL` added noise, finite-difference velocity features amplify high-frequency noise across all trend-extrapolating models (`GRU 21.47`, `TCN 22.14`, `Ridge 23.07` vs `Persistence 20.49 mg/dL`), establishing a clear sensor-quality boundary (`SD >= 15 mg/dL`) above which unfiltered derivative features degrade below zero-order hold.

---

## 4. Phase 5 — ONNX Opset-17 Parity & Local Edge Benchmark (Host Verification)

| Model ID | ONNX Export | Active Runtime | Max Parity Diff vs Source (`mg/dL`) | Batch-1 Median Latency (`ms`) | P95 (`ms`) | P99 (`ms`) | Throughput (`pred/s`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `iints-persistence-glucose-v1` | JSON bundle | `numpy_edge_fp32` | `0.000000` | `0.0044` | `0.0065` | `0.0738` | `139,295` |
| `iints-ridge-glucose-v1` | JSON bundle | `numpy_edge_fp32` | `0.000000` | `0.0090` | `0.0097` | `0.0172` | `97,647` |
| `iints-gru-glucose-v1` | `exported_opset_17` (`.onnx` verified) | `onnxruntime:CPUExecutionProvider` | **`0.000057`** | **`0.0628`** | `0.0728` | `0.1034` | `15,184` |
| `iints-tcn-glucose-v1` | `exported_opset_17` (`.onnx` verified) | `onnxruntime:CPUExecutionProvider` | **`0.000073`** | **`0.0550`** | `0.0844` | `0.1749` | `16,007` |

> **Ready Commands for Official OhioT1DM & Physical NVIDIA Jetson Orin Nano Execution:**
> - **When OhioT1DM XMLs are available:**
>   `python tools/forecasting/run_full_neural_jetson_pipeline.py --dataset ohiot1dm --data-path OhioT1DM-volledig --epochs 40 --seeds "11,23,42,67,89" --out-dir results/neural_forecasting_ohiot1dm`
> - **On NVIDIA Jetson Orin Nano Super (JetPack 6.2.1):**
>   See [JETSON_ORIN_NANO_SETUP.md](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/docs/neural_forecasting/JETSON_ORIN_NANO_SETUP.md) to compile `.onnx` $\to$ FP16 TensorRT `.plan` via `/usr/src/tensorrt/bin/trtexec --fp16` and capture live `tegrastats` (`VDD_IN` mW & dynamic mJ/prediction).
