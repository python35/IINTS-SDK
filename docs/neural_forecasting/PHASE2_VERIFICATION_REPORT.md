# IINTS Neural Forecasting v1 — Phase 2 Independent Verification Gate Report

> **Verification Date (Local / UTC):** `2026-11-27T20:41:00+01:00` (`2026-11-27T19:41:00Z`)  
> **Scope & Safety Boundary:** Pre-clinical in-silico and retrospective research software verification only (`clinical_use=False`, `clinical_validation="none"`). Zero insulin-delivery controllers, pump drivers, or hardware actuation paths were modified or connected to forecasting outputs.

---

## 1. Exact Commands Executed

All verification steps were executed independently in PowerShell from `c:\Users\runeb\Documents\IINTS\IINTS-SDK` using the project environment `.\.venv-stress\Scripts\python.exe` (`Python 3.14.7`, `pytest 9.1.1`):

```powershell
# 1A. Independent Forecasting + Adversarial Leakage & Baseline Test Suite
$env:PYTHONPATH = "src"
.\.venv-stress\Scripts\python.exe -m pytest --basetemp .pytest_gate_tmp tests/forecasting -v --tb=short

# 1B. SDK 2.0 & Research Lab Regression Suites
.\.venv-stress\Scripts\python.exe -m pytest --basetemp .pytest_gate_tmp tests/sdk2 tests/research -q --tb=short

# 1C. Full Multi-Package SDK Regression Sweep (7 Test Suites, 925 Tests Total)
.\.venv-stress\Scripts\python.exe -m pytest --basetemp .pytest_gate_tmp `
    tests/forecasting tests/sdk2 tests/research tests/core tests/analysis tests/algorithm tests/validation -q --tb=short

# 1D. End-to-End Synthetic Baseline CLI Runs (Repeatability Run A & Run B, N=12 Virtual Subjects, seed=42)
.\.venv-stress\Scripts\python.exe -m iints.cli.cli forecasting evaluate-baselines `
    --dataset iints_virtual --virtual-subjects 12 --seed 42 --out-dir results/phase2_gate_virtual_runA

.\.venv-stress\Scripts\python.exe -m iints.cli.cli forecasting evaluate-baselines `
    --dataset iints_virtual --virtual-subjects 12 --seed 42 --out-dir results/phase2_gate_virtual_runB

# 1E. Model Registry Inspection & OhioT1DM Readiness Gate Checks
.\.venv-stress\Scripts\python.exe -m iints.cli.cli forecasting registry-list `
    --registry-dir results/phase2_gate_virtual_runA/model_registry
```

---

## 2. Test Suite Execution Results

| Test Suite Scope | Collected | Passed | Failed | Skipped | Errors | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `tests/forecasting/` (`test_phase1_phase2_baselines.py` + `test_neural_robustness_and_jetson.py`, incl. 5 new adversarial tests) | `15` | **`15`** | `0` | `0` | `0` | 100% green (`exit_code = 0`). |
| `tests/sdk2/` + `tests/research/` (SDK 2.0 & Research Lab regression suites) | `261` | **`258`** | `0` | `3` | `0` | 100% green; 3 skips are optional PyTorch-only tests (`torch` not installed in `.venv-stress`). |
| Full 7-Directory SDK Sweep (`forecasting`, `sdk2`, `research`, `core`, `analysis`, `algorithm`, `validation`) | `925` | **`903`** | `1` | `21` | `0` | Only failure is pre-existing `tests/core/test_stress_events.py` (see note below). |

### Notes on Existing SDK Regression Findings
1. **Pre-existing uncommitted `core` failure (`tests/core/test_stress_events.py::test_simulator_applies_physiological_stress_event`):** Observed `max(stressed) = 151.08 mg/dL` vs `max(base) + 10.0 = 152.11 mg/dL` (`+8.97 mg/dL` difference instead of `> +10.0 mg/dL`). Git diff inspection confirmed this originates from pre-existing uncommitted physiological realism edits in `src/iints/core/patient/bergman_model.py` and `src/iints/core/simulator.py` (`R4` EGP suppression + `D2` half-open interval endpoint semantics documented in `docs/DEFECT_REGISTER_NL.md`), completely unrelated to `iints.forecasting`. Per the research-only gate rules, core insulin/simulation modules and existing tests were left strictly untouched.
2. **Windows `pytest` temporary symlink quirk:** Running `pytest` without `--basetemp` on Windows 11 raises `PermissionError: [WinError 5]` during `pytest_sessionfinish` when unlinking `%TEMP%\pytest-of-runeb\pytest-current` (consistent with the symlink note in `docs/DEFECT_REGISTER_NL.md`). Passing `--basetemp .pytest_gate_tmp` resolves session cleanup cleanly with zero test errors.

---

## 3. Bugs, Vulnerabilities & Repository Defects Found and Fixed

During this independent Phase 2 audit, **six concrete code/packaging defects and methodological edge cases** were identified on top of the initial implementation, fixed in source (where in scope), and locked down with five new adversarial unit tests:

1. **Silent Zero-Weight Collapse in `RidgeCGMPredictor.fit()` on `NaN`/`Inf` Validation Targets (`src/iints/forecasting/models/ridge.py` — FIXED):**
   - *Defect:* `RidgeCGMPredictor.fit()` did not check `np.isfinite(y_train)` or `np.isfinite(y_val)`. When `y_val` (or `X_val`) contained a single `NaN`, `val_mae` evaluated to `NaN`, causing `if val_mae < best_mae:` (`NaN < inf`) to evaluate to `False` for every `alpha` in `alpha_grid`. The model silently retained its initialized `intercept = 0.0` and `coef = np.zeros(L)`, predicting `0.0 mg/dL` everywhere without raising an exception.
   - *Fix:* Enforced strict shape and `np.all(np.isfinite(...))` validation across `X_train`, `y_train`, `X_val`, `y_val`, and `predict(X)`. Pinned by `test_adversarial_target_column_leakage_and_nan_validation_guards`.

2. **Accidental Target-Column Leakage Vulnerability in `PersistencePredictor.predict()` (`src/iints/forecasting/models/persistence.py` — FIXED):**
   - *Defect:* Although `PersistencePredictor.fit()` recorded `self._input_length = 12`, `predict(X)` never verified `X.shape[1] == self._input_length` and only checked `np.isfinite(X[:, -1])` (ignoring `NaN` in historical columns `X[:, :-1]`). Passing an accidentally un-sliced `[X_test | y_test]` array of width `13` would have returned `X[:, -1] == y_test` (`MAE = 0.0 mg/dL`).
   - *Fix:* Enforced `arr.shape[1] == self._input_length` (when fitted) and `np.all(np.isfinite(arr))` across the entire window in both `PersistencePredictor` and `RidgeCGMPredictor`. Pinned by `test_adversarial_target_column_leakage_and_nan_validation_guards`.

3. **Conflicting Duplicate Timestamps Silently Admitted (`src/iints/forecasting/data/ohio_adapter.py` & `windows.py` — FIXED):**
   - *Defect:* `_finalize_canonical_stream()` used `ts_series.duplicated(keep="first")` unconditionally. While benign for exact packet repeats (same timestamp, identical glucose), two contradictory readings at the exact same timestamp (e.g., `115 mg/dL` and `245 mg/dL`) left the first row marked `is_valid=True, validity_flags="ok"`, allowing ambiguous measurements into input/target windows.
   - *Fix:* Added group-level conflict detection: if duplicate rows at timestamp $t$ have non-finite or differing glucose values (`max - min > 1e-6`), **all** rows at $t$ are marked `is_valid=False` with `conflicting_timestamp_values`, and `windows.py` retains the invalid primary timestamp sentinel so `bad_rows_prefix` rejects every input or target window touching $t$. Exact telemetry repeats still deduplicate cleanly. Pinned by `test_adversarial_conflicting_duplicate_timestamps_rejected`.

4. **Hardcoded Index Offset `range(idx - 3, idx + 4)` & Implicit Span Drift Tolerance (`src/iints/forecasting/data/windows.py` & `schemas.py` — FIXED):**
   - *Defect:* Target matching searched only `idx - 3 .. idx + 3` around `np.searchsorted(t_min, desired_target_min)`, which could miss a valid `+30 min` target if $\ge 4$ invalid/burst rows occurred inside the `±2.5 min` tolerance window. In addition, `windows.py` computed `span_tol = 3.75 min` (`[51.25, 58.75] min`) while `PHASE1_AUDIT_AND_PROTOCOL.md` specified `[51.0, 59.0] min` (`55.0 ± 4.0 min`).
   - *Fix:* Added explicit `max_span_drift_minutes: float = 4.0` to `WindowSpec` (aligning code and protocol to `[51.0, 59.0] min`) and replaced fixed index offsets with exact timestamp range search via `np.searchsorted(..., side="left" / "right")`. Pinned by `test_adversarial_dense_invalid_rows_near_target_and_future_sensor_isolation`.

5. **Partial-Cohort / Config-Dataset Mismatch Guards (`src/iints/forecasting/evaluation/metrics.py` — FIXED):**
   - *Defect:* `compare_models_by_subject()` performed an inner join without verifying identical subject sets or identical per-subject `n_samples`, and `run_phase2_baseline_benchmark()` did not check `config.dataset == dataset` when both arguments were supplied.
   - *Fix:* Added explicit `ValueError` guards for both cohort/sample-count parity and `config.dataset` consistency, and included per-subject `n_samples` in the paired comparison table. Pinned by `test_adversarial_legacy_ohio_csv_stubs_rejected_and_cohort_alignment_guarded`.

6. **CRITICAL REPOSITORY / GIT TRACKING FINDING (`src/iints/forecasting/models/` Untracked in Commit `7485932` — DOCUMENTED FOR STAGING):**
   - *Finding:* Commit `7485932` (`Add IINTS Neural Forecasting v1 ...`) did **not** include `src/iints/forecasting/models/` (`base.py`, `persistence.py`, `ridge.py`, `gru.py`, `tcn.py`, `__init__.py`) because `.gitignore` previously contained an unanchored `models/` rule before `.gitignore` was updated in the working tree (`!src/iints/forecasting/models/**`). A clean clone of `7485932` without the working tree would fail on `import iints.forecasting`.
   - *Required Action Before Next Commit:* Stage both `.gitignore` and `src/iints/forecasting/models/` (`git add .gitignore src/iints/forecasting/models/`). Notice also that commit `7485932` already committed prototype Phase 3–5 modules (`gru.py`, `tcn.py`, `robustness.py`, `deployment/`, `studio/app.py`) ahead of this Phase 2 Verification Gate; their status is audited transparently in Section 8.

---

## 4. Independent Data Leakage Audit

| Audit Requirement | Implementation Mechanism | Verification Proof | Verdict |
| --- | --- | --- | --- |
| **Official OhioT1DM train/test separation** | `load_ohiot1dm_dataset()` tags `*-ws-training.xml` as `source_split="train"` and `*-ws-testing.xml` as `source_split="test"`. `build_partitioned_windows()` verifies `min(test.timestamp) > max(train.timestamp)` per subject or raises `DataLeakageError`. | `test_adversarial_cross_split_overlap_raises_data_leakage_error` + verified across all 12 virtual subjects. | **PASS** |
| **Chronological train/validation split & strict embargo** | Within each subject's `source_split="train"` windows, `train_fit` takes windows with `target_ts <= cutoff_target_ts` (80% quantile), while `val` takes **only** windows with `window_start_ts > max(train_fit.target_ts)`. Boundary windows where `window_start_ts <= max(train_fit.target_ts) < target_ts` are purged (`embargo_purged_count`). | On Dataset A (`N=12`), `204` boundary windows (`17` per subject) were purged; `min(val.window_start_ts) > max(train_fit.target_ts)` and `min(test.window_start_ts) > max(val.target_ts)` hold strictly for all `12/12` subjects. | **PASS** |
| **Train-only normalization (`TrainOnlyStandardScaler`)** | `scaler.fit(X_train)` runs strictly on `partitioned.train_fit.X`; `val` and `test` call `scaler.transform()` only. | Poisoning `X_val` with `-50,000` and `y_val` with `+99,999` leaves `scaler.mean_mgdl` and `scaler.std_mgdl` bit-for-bit identical (`test_embargo_and_poisoning_data_leakage_proofs`). | **PASS** |
| **Ridge hyperparameter isolation** | `RidgeCGMPredictor.fit(X_train, y_train, X_val, y_val)` selects `alpha` strictly by `val` MAE; `partitioned.test` is never passed to `fit()`. | Code inspection (`metrics.py` L247–252) + `test` isolation checks. | **PASS** |
| **Zero future lookahead & zero gap interpolation** | `_extract_stream_windows()` extracts backward slices `g[i-L+1 : i+1]` without spline/linear interpolation across missing/invalid rows; any gap `> 6.5 min` or invalid row increments `bad_steps_prefix` / `bad_rows_prefix` and rejects the window. | Mutating all post-origin readings (`t > origin_ts`, except `target_ts`) to `580 mg/dL` leaves extracted `X` bit-identical (`test_adversarial_dense_invalid_rows_near_target_and_future_sensor_isolation`); 45-min gap bridging rejected (`test_ohiot1dm_xml_adapter_quality_flags_and_zero_gap_interpolation`). | **PASS** |
| **Exact 12-sample / 55-minute / 30-minute convention** | `WindowSpec` defines `n_input_samples = 12` at nominal $\Delta t = 5.0\text{ min}$: $\mathbf{x}_t = [G_{t-55}, G_{t-50}, \dots, G_{t-5}, G_t]^\top$ (`12` five-minute bins, exact elapsed span $t - (t-55) = 55.0\text{ min}$, permitted clock jitter `[3.5, 6.5] min/step` and `[51.0, 59.0] min` total span), forecasting $\hat{G}_{t+30}$ at $+30.0 \pm 2.5\text{ min}$ (`6` steps ahead). | Verified in `WindowSpec.elapsed_span_minutes == 55.0`, `PHASE1_AUDIT_AND_PROTOCOL.md`, `BASELINE_EVALUATION_REPORT.md`, and `test_window_spec_12_samples_55_minute_elapsed_span_definition`. | **PASS** |

---

## 5. Analytical Baseline Correctness & Registry Verification

1. **Analytic Two-Participant Ramp Proof (`test_invalid_target_is_excluded_and_exact_analytic_metrics_match`):**
   - **Subject A (`test`):** Exact linear ramp $G(k) = 100 + 2k\text{ mg/dL}$ ($+2\text{ mg/dL}$ per 5-min step $\implies +12.0\text{ mg/dL}$ per 30-min horizon).
     - `PersistencePredictor`: Verified exact `MAE = 12.000000000`, `RMSE = 12.000000000`, `MedAE = 12.000000000 mg/dL`.
   - **Subject B (`test`):** Exact linear descent $G(k) = 200 - 1k\text{ mg/dL}$ ($-6.0\text{ mg/dL}$ per 30-min horizon) with an injected `NaN` (`is_valid=False`) target at $k = 25$.
     - Corrupted target row cleanly excluded (`np.all(np.isfinite(part.test.y)) == True`).
     - `PersistencePredictor`: Verified exact `MAE = 6.000000000`, `RMSE = 6.000000000`, `MedAE = 6.000000000 mg/dL`.
   - **Per-Participant Aggregation:** Verified `mean_subject_mae = (12.0 + 6.0) / 2 = 9.000000000 mg/dL` (weighting subjects equally rather than pooling sample counts).
   - **`RidgeCGMPredictor`:** Verified input shape `(N, 12)` $\to$ output shape `(N,)` and exact recovery of the linear difference operator $\hat{y} = x_{-1} + 6(x_{-1} - x_{-2})$ across both subjects (`MAE < 1e-3 mg/dL`).
2. **Repeatability & Model Registry Integrity (`results/phase2_gate_virtual_runA` vs `runB`):**
   - Two independent CLI runs (`seed=42`, `N=12`) produced **bit-identical** `test_pooled_summary.csv`, `test_per_subject.csv`, and `test_by_glycemic_range.csv` (`CSV_REPEATABILITY_EXACT = True`).
   - `ForecastingModelRegistry` verified SHA-256 checksums for `iints-persistence-glucose-v1` (`bd26b104fe6438e8...`) and `iints-ridge-glucose-v1` (`8093b9da5c85ad6c...`), restoring both models with `< 1e-12 mg/dL` prediction difference against live evaluation.

---

## 6. Dataset Availability, Provenance & Readiness Audit

| Dataset / Path | Benchmark Tier | Local Status | Readiness & Governance Finding |
| --- | --- | --- | --- |
| **Official `OhioT1DM` XMLs (`OhioT1DM-volledig/` or parent dirs)** | `primary_ohiot1dm` (`is_synthetic=False`) | **MISSING LOCALLY (BLOCKING DEPENDENCY)** | Searched workspace and parent directory (`*-ws-training.xml`, `*-ws-testing.xml`): **0 official XML files present**. `load_ohiot1dm_dataset("OhioT1DM-volledig")` cleanly raises `FileNotFoundError` with UNC Charlotte DUA instructions and **never** substitutes synthetic or CareLink data. |
| **Legacy Repo Folder `data_packs/public/ohio_t1dm/`** | *Unverified legacy demo stubs — DO NOT USE* | Present (`patient_559`, `563`, `570` CSV snippets) | Contains tiny 20–80 row CSV snippets (`941–3,797 bytes`) dated `2023-01-01` whose `metadata.yaml` contradicts the files (`declared data_points: 16128`, `insulin_regimen: MDI` vs OhioT1DM pump cohort — already logged as open defect `B1` in `docs/DEFECT_REGISTER_NL.md`). Verified that `load_ohiot1dm_dataset("data_packs/public/ohio_t1dm")` **refuses** these files (`FileNotFoundError: No OhioT1DM .xml files found`). |
| **Personal `CareLink` Exports (`dataset="carelink"`)** | `personal_exploratory_only` (`is_synthetic=False`) | Optional secondary adapter only | Strictly isolated behind explicit `--dataset carelink --data-path <csv>`; never auto-loaded or mixed into `ohiot1dm`. |
| **Synthetic `iints_virtual` (`Dataset A`)** | `synthetic_software_validation` (`is_synthetic=True`) | **Available & Executed (`N=12`, `seed=42`)** | `12` virtual T1D subjects (`9 dev`, `3 unseen`), `47,700` valid 5-min CGM observations (`10` train days + `4` test days/subject), `228` simulated CGM dropout gaps (`> 6.5 min`). Every output carries `is_synthetic=True`. |

---

## 7. Executed Experimental Results (Software Validation Only)

> [!WARNING]
> **SYNTHETIC SOFTWARE VALIDATION ONLY (`dataset="iints_virtual"`, `is_synthetic=True`):** The metrics below prove end-to-end mathematical and software correctness on simulated IINTS Virtual Patient trajectories (`seed=42`). They are **NOT** human clinical data and **NOT** evidence of OhioT1DM forecasting performance.

### 7.1 Partition Counts & Selected Hyperparameters (`N = 12` Virtual Subjects)
- **Extracted Contiguous Windows:** `train_fit = 25,356` | `val = 6,144` | `embargo_purged = 204` (`17`/subject) | `official_test = 12,396` (`1,033`/subject).
- **Train-Only Scaler (`train_fit` only):** `mean = 153.50 mg/dL`, `std = 44.10 mg/dL`.
- **Ridge Validation Tuning (`val` MAE only across `[0.1, 1.0, 10.0, 50.0, 200.0, 1000.0]`):** Selected `alpha = 50.0` (`val MAE = 11.95 mg/dL` vs Persistence `val MAE = 15.12 mg/dL`).

### 7.2 Held-Out Test Set Summary (`12,396` Windows Across `12` Virtual Subjects)

| Model ID | Synthetic | Test Windows | Pooled MAE (mg/dL) | Pooled RMSE (mg/dL) | MedAE (mg/dL) | P95 Error (mg/dL) | Clarke A+B (%) | Subject Mean ± SD MAE | Subject Median (IQR) MAE |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `iints-persistence-glucose-v1` | `True` | `12,396` | `15.913` | `22.160` | `11.100` | `49.625` | `99.693%` | `15.913 ± 0.398` | `15.865 (0.544)` |
| `iints-ridge-glucose-v1` | `True` | `12,396` | `12.466` | `17.293` | `9.301` | `36.982` | `99.750%` | `12.466 ± 0.479` | `12.454 (0.587)` |

- **Paired Subject-Level Comparison (`Ridge - Persistence`, `N = 12` virtual subjects):**
  - **Improved Subjects:** `12 / 12` (`min ΔMAE = -4.18 mg/dL`, `max ΔMAE = -2.00 mg/dL`).
  - **Mean Paired ΔMAE:** `-3.447 mg/dL` (`95%` Subject Bootstrap CI: `[-3.762, -3.084]`, Median ΔMAE: `-3.628`, IQR: `0.707`).
  - **Exact Two-Sided Wilcoxon Signed-Rank:** `p = 0.00048828125` (`2^-11`, the exact theoretical minimum attainable two-sided p-value for `N = 12` non-tied pairs).
- **Critical Stratified Diagnostic Observed (`results/phase2_gate_virtual_runA/BASELINE_EVALUATION_REPORT.md`):**
  - Across rising (`> +1 mg/dL/min`, `n=1,369`) and falling (`< -1 mg/dL/min`, `n=934`) regimes, `Ridge` substantially reduces MAE vs `Persistence` (`18.68` vs `31.99 mg/dL` rising; `8.86` vs `17.44 mg/dL` falling).
  - **However**, in the true-target hypoglycemia stratum (`< 70 mg/dL`, `n = 30`), global L2 `Ridge` exhibits **higher** MAE (`18.14 mg/dL`) than `Persistence` (`8.39 mg/dL`) due to linear shrinkage toward the training mean (`153.50 mg/dL`). This highlights why glycemic-range stratification is mandatory when evaluating neural models in Phase 3.

### 7.3 Official OhioT1DM Benchmark Results (`dataset="ohiot1dm"`)
- **Status:** _Not executed — 0 human OhioT1DM results exist locally because the official UNC Charlotte XML dataset is not yet present on disk._

---

## 8. Scientific Reporting Audit & Remaining Limitations

### 8.1 Strict Classification of Repository Artifacts & Claims

| Category | Repository Location | Exact Scientific Status & Required Framing |
| --- | --- | --- |
| **1. Previously Completed Simulation Study (`Study 001`)** | `results/study_001_full_100/` (`N=100`, commit `7ec13dc`) & `results/study_001_cgm_dropout/` (`N=20`, commit `a3848a5`) | **Separate mechanistic simulation benchmark** (`iints.research`). Evaluates `hovorka_graybox_v2` (`MAE = 8.43 mg/dL` at `0m` dropout) using **known insulin + announced meal inputs** and the **same Hovorka ODE family** against **noiseless `true_plasma_glucose`**. Must **never** be cited as an OhioT1DM or univariate `iints.forecasting` result. |
| **2. Newly Implemented & Verified Phase 1–2 Forecasting Pipeline** | `src/iints/forecasting/{schemas,data,evaluation/metrics,models/persistence,models/ridge,training/registry}` | **Software-verified & hardened** (`15/15` unit + adversarial leakage tests green). Strictly univariate 12-sample CGM $\to +30\text{ min}$ noisy CGM target. |
| **3. Prematurely Scaffolded Phase 3–5 Prototype Modules & Synthetic Run** | `src/iints/forecasting/{models/gru,models/tcn,evaluation/robustness,deployment/*}` & `results/neural_forecasting_v1/` | **Prototype code & synthetic Windows-CPU NumPy fallback run** committed in `7485932`. Executed solely on synthetic `iints_virtual` (`N=12`) using analytical NumPy CPU fallbacks (`torch`, `onnx`, `onnxruntime`, and `trtexec` are not installed in `.venv-stress`, and no physical Jetson Orin Nano measurements were captured). Must be treated strictly as synthetic prototype scaffolding until re-verified on PyTorch/Jetson and real OhioT1DM XMLs. |
| **4. Unverified / Proposed Primary Benchmarks** | Official `OhioT1DM` (`N=12` human adults) + physical `Jetson Orin Nano Super` (`JetPack 6.2.1` TensorRT / `tegrastats` `VDD_IN`) | **UNVERIFIED / NOT YET EXECUTED.** Blocked on local placement of authorized OhioT1DM XML files and on-device Jetson execution. |

### 8.2 Methodological Qualifications on Prior `Study 001` Reports (Documented Without Modifying Historical Files)
1. **Asymptotic p-values on arbitrary synthetic sample sizes (`p = 3.90e-18` / `4.68e-17`):** In `results/study_001_full_100/SCIENTIFIC_REPORT.md`, `N = 100` virtual profiles are parametric draws from a synthetic distribution (`src/iints/research/statistics.py` uses `scipy.stats.wilcoxon` default normal approximation for $N=100$). Consequently, even clinically negligible paired shifts (`+0.02 mg/dL` at 5-min dropout) yield $p \approx 10^{-15}$. Effect sizes (`mean_delta_mae`, `dropout_mae`) and 95% CIs carry the substantive meaning, not raw p-values.
2. **Nuance on `Study 001` Hypothesis `H2` & OOD Nocturnal Descent:** While `hovorka_graybox_v2` achieved the lowest absolute MAE (`8.43 -> 8.85 mg/dL` at 30m dropout), its paired degradation slope (`+0.42 mg/dL`) was smaller than `persistence_v1` (`+0.64`) and `ridge_ml_v1` (`+0.63`) **but larger** than `ar2_v1` (`+0.25 mg/dL`, which started from a much higher baseline `14.76 mg/dL`). Moreover, in `ood_nocturnal_descent_dropout` (`0m`), `persistence_v1` (`11.22 mg/dL`) outperformed `hovorka_graybox_v2` (`12.58 mg/dL`).
3. **Commit-version difference between `study_001_cgm_dropout` (`N=20`) and `study_001_full_100` (`N=100`):** `ar2_v1` changed from `25.98 mg/dL` (`a3848a5`) to `14.76 mg/dL` (`7ec13dc`) after an AR(2) update between those two commits; the two folders must not be pooled as if generated by identical code.

### 8.3 Remaining Scientific Limitations for `iints.forecasting` v1
- **Small human cohort size on OhioT1DM (`N = 12`):** Even with exact Wilcoxon signed-rank (`p_min = 0.000488`), 12 participants provide modest statistical power and represent adult Medtronic Enlite pump users (~2018–2020 sensor generation). Multi-seed neural runs (`5` seeds) **must** average predictions/errors within each participant before cross-participant testing so `N` is never inflated from `12` to `60`.
- **Univariate observability ceiling:** Without insulin boluses, basal modulation, carbohydrate announcements, or physical activity, univariate 12-sample CGM models cannot anticipate unannounced meals or boluses before glucose begins to inflect.
- **Hypoglycemia sample sparsity & shrinkage bias:** As demonstrated on Dataset A (`n = 30` hypo test windows out of `12,396`), overall MAE improvements can mask worse error in `< 70 mg/dL` due to regression-to-the-mean; range-stratified reporting remains mandatory.

---

## 9. Explicit Phase 2 Gate Decision

**DECISION:** **`CONDITIONAL GO` FOR PHASE 3–5 TECHNICAL / NEURAL ENGINEERING — `BLOCKED (NO-GO)` FOR HUMAN BENCHMARK CLAIMS UNTIL OFFICIAL OHIOT1DM XML FILES ARE SUPPLIED**

1. **Technical Pipeline Verdict (`GO`):** The Phase 1–2 data ingestion, XML safety, anomaly/conflict rejection, chronological embargo partitioning, train-only normalization, Persistence and Ridge baselines, SHA-256 Model Registry, and small-$N$ exact statistical evaluation are **independently verified and technically sound** (`15/15` forecasting & adversarial tests passing; bit-exact synthetic repeatability confirmed).
2. **Mandatory Pre-Flight Checklist Before Formal Phase 3–5 Execution:**
   - **Fix Git tracking before committing:** Stage `src/iints/forecasting/models/` alongside `.gitignore` so the models package is tracked in version control.
   - **Install PyTorch + ONNX Runtime (`pip install torch onnx onnxruntime`):** Required so Phase 3–5 GRU/TCN training and ONNX parity checks run on real PyTorch/ONNX backends rather than the host NumPy fallback.
   - **Supply Official OhioT1DM XMLs (`OhioT1DM-volledig/`):** Obtain authorized `*-ws-training.xml` and `*-ws-testing.xml` files under the UNC Charlotte DUA and run `iints forecasting validate-data --dataset ohiot1dm --data-path OhioT1DM-volledig` + `evaluate-baselines` before claiming any real-world forecasting results.
