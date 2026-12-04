# Pre-Registered Frozen `v2` Protocol (`HUPA-UCM 2024` Untouched External Validation & `AZT1D` Diagnostic Verification)

- **Protocol ID**: `IINTS-V2-HUPA-UCM-EXTVAL-FROZEN-V1`
- **Status**: Locked on disk **strictly before any `v1` or `v2` model inference on `HUPA-UCM`**
- **Safety Policy**: `clinical_use = False`, `medical_device = False`

## 1. Strict Three-Cohort Role Separation

| Cohort | Sensor & Therapy | Subjects | Methodological Role |
| :--- | :--- | :---: | :--- |
| **`OhioT1DM` (`2018/2020`)** | Medtronic Enlite (`5m`) + open-loop Medtronic `530G/630G` | `12` | Training & threshold calibration cohort (`v1` weights + `OhioT1DM` `val_tune` gate thresholds). |
| **`AZT1D` (`2025`, `CC BY 4.0`)** | Dexcom G6 Pro (`5m`) + Tandem t:slim X2 Control-IQ AID | `25` | Untouched external confirmatory cohort for `v1` (immutable in `results/azt1d_external_validation/`); **Post-`v1` Diagnostic Cohort** for `v2` (`results/azt1d_v2_diagnostic_comparison/`). |
| **`HUPA-UCM` (`2024`, `CC BY 4.0`)** | Abbott FreeStyle Libre (`15m` anchor-guarded) + Medtronic/Roche/MDI | `25` | **Untouched Third External Confirmatory Cohort** for **both `v1` and `v2`** (`results/hupa_ucm_external_validation/`). |

## 2. Anti-Interpolation-Leakage Guard on `HUPA-UCM`

Forensic inspection of the raw hospital sensor exports in Mendeley `3hbcscwz44` revealed two upstream preprocessing artifacts in `HUPAxxxxP.csv`:
1. `basal_rate` is stored in `U / 5 min` (`= U/hr / 12`), and `carb_input` is stored in Spanish *raciones* (`10 g`) on 21 subjects vs direct grams on the 4 Roche pump subjects (`HUPA0002P`, `HUPA0004P`, `HUPA0011P`, `HUPA0022P`).
2. `HUPA0002P`–`HUPA0028P` linearly interpolated 15-minute FreeStyle Libre anchors onto a 5-minute grid (and bridged multi-hour missing intervals via straight-line interpolation in e.g. `HUPA0009P`).
To guarantee **zero future lookahead**, [hupa_ucm_adapter.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/data/hupa_ucm_adapter.py) rejects multi-step synthetic gap bridges (`>= 9` collinear centers) and restricts every forecast origin $t_0$, window boundary $t_0 - 60\text{m}$, and target $t_0 + h$ (`+15, +30, +60, +90m`) strictly to true uninterpolated sensor anchors.

## 3. Locked `v2` Architecture (`Zero` Retraining)

1. **`v2_tdd_physics_gated_static` (`3,196 B` INT8 ROM + `16 B` causal TDD SRAM, `0` online target feedback)**:
   - `CausalTDDAdaptiveExogenousScaler` (`eta = 0.0025`, `C^1` knee at `3.0 sigma` -> `4.5 sigma`) + `HypoPreservingPhysicsGatedV2` routing lazily between frozen `Micro-C12 Std INT8` (`1,964 B`) and frozen `Nano-C8 Fault-KD INT8` (`1,216 B`).
2. **`v2_tdd_physics_gated_online_quarantined` (`+1,232 B` SRAM)**:
   - Adds lag-safe (`target_ts <= origin_ts`) online head + Robbins-Monro CQR adaptation driven solely by **observed sensor CGM**, quarantining updates whenever `gate_phys >= 0.25`.
