# Pre-Registered Frozen External Validation Protocol (`AZT1D 2025`)

- **Protocol ID**: `IINTS-AZT1D-EXTVAL-FROZEN-V1`
- **Status**: Locked on disk **prior to any neural model inference on `AZT1D`**
- **Safety Gate**: `clinical_use = False`, `medical_device = False` (pre-clinical algorithmic research only; never connected to insulin delivery or clinical decision-making)
- **Git Commit at Lock**: `bac3be8368a64ee4095a21790993e20acc870bdc`

---

## 1. Dataset Provenance, License & Modality Verification

- **Official Dataset**: *AZT1D: A Real-World Dataset for Type 1 Diabetes* (Khamesian, Arefeen, Thompson, Grando, Ghasemzadeh; Arizona State University & Mayo Clinic Arizona, IRB `#23-003065`).
- **Official Source & DOI**: Mendeley Data v1 (`2025-05-27`), DOI `10.17632/gk9m674wcx.1`.
- **License**: Creative Commons Attribution 4.0 International (`CC BY 4.0`).
- **Verified Official Archive SHA-256**: `2c6b4183fdc729c708c1b3230ab1988d2c9006dd35729537f2de07f649f0d113` (`776,131,685` bytes).
- **Canonical Input Files**: Exclusively the `25` canonical participant CSVs `CGM Records/Subject <1..25>/Subject <1..25>.csv` (`AZ01`–`AZ25`). Auxiliary author scratch files under `Visual Statistics/` are excluded.

## 2. Frozen Model Weights & Cryptographic Hashes

Zero training, fine-tuning, distillation, weight selection, scaler refitting, or threshold adjustment is permitted on `AZT1D`. Only the three frozen `<2 KB` `INT8` models exported in `OhioT1DM` Round 8 (`job-20261130T110647Z-b146347a`) are evaluated against non-neural baselines (`persistence`, `linear_trend_damped`):

| Variant Key | Model ID | Params | INT8 ROM | Checkpoint JSON SHA-256 | Static Firmware `CQR_LO` (`+15,+30,+60,+90m`) | Static Firmware `CQR_HI` (`+15,+30,+60,+90m`) |
| --- | --- | ---: | ---: | --- | --- | --- |
| `iints_micro_c12_std` | `iints-micro-c12-pkpd-std-v1-int8` | `1,484` | `1,964 B` | `3797d9ab336775b81291744e6fb585fecf9d0b10d5e53a8a48dcc07e98e9b86d` | `[5.148, 7.131, 11.086, 16.337]` | `[-1.231, -0.686, -3.348, -3.986]` |
| `iints_micro_c12_fault_kd` | `iints-micro-c12-pkpd-fault-kd-v1-int8` | `1,484` | `1,964 B` | `e722f837852a346b460530592eb136ae3d75071d7074a1a3d72d09645057ca09` | `[7.638, 8.913, 9.082, 11.516]` | `[-1.542, -1.782, -3.382, -4.493]` |
| `iints_nano_c8_fault_kd` | `iints-nano-c8-pkpd-fault-kd-v1-int8` | `868` | `1,216 B` | `6981e13cbf0a8b60c7f0b4c79c2f6492c4784924c68fdcfb85cca64dbd83986d` | `[9.597, 11.921, 15.880, 18.069]` | `[-1.490, -1.932, -4.210, -5.090]` |

## 3. Frozen Preprocessing, Causal PK/PD & Inclusion Criteria

1. **Participant Inclusion (`N = 25 / 25`)**: All `25` canonical participants (`AZ01`–`AZ25`) are included without post-hoc exclusion. Real-world cohort shifts—including closed-loop **Tandem t:slim X2 Control-IQ AID**, **Dexcom G6 Pro** sensors, older demographics (`12/25` aged `>= 65 yr`), unannounced meals (`AZ23` with `0` logged carb events), high insulin requirements (`AZ01` & `AZ11` `> 140 U/day`), and upstream PDF-OCR basal outliers (`> 15 U/hr` masked to `NaN`)—are evaluated transparently as empirical findings.
2. **Causal PK/PD & Frozen Scaler**:
   - Biexponential Hovorka/Wilinska compartments (`tau_insulin = 55 min`, `tau_carb = 45 min`).
   - Tandem PDF hourly `Basal` rows (`[H:00, H+1:00)`) are lagged by `+60 min` so hourly summaries enter `IOB` strictly after hour completion, referenced to a causal expanding median over prior valid basal ticks `<= t`.
   - Exogenous channels `[iob_units, insulin_activity, cob_grams, carb_ra, circadian_sin, circadian_cos]` are standardized exclusively with the frozen `OhioT1DM` `train_fit` moments:
     - `EXO_MEAN = [2.40021999, 0.107033114, 10.0105195, 0.609199413, -0.0135827563, 0.0217431567]`
     - `EXO_STD  = [3.69552397, 0.148188838, 19.2100968, 1.03897184, 0.699513128, 0.714159735]`
3. **Window Inclusion**: `L = 12` (`60 min`) contiguous valid 5-minute samples (`glucose_mgdl` in `[20, 600]`, `dt <= 6.5 min`, no conflicting duplicate timestamps), Common-Origin matched across `+15, +30, +60, +90 min`.
4. **Fixed Alarm Rules (`30 min` refractory cooldown, `0` tuning)**:
   - `Rule_F1_fixed_p50`: $\max(\hat{P}_{15\text{m}}, 0.90\hat{P}_{30\text{m}}, 0.60\hat{P}_{60\text{m}}) \ge 0.50$
   - `Rule_F2_fixed_p35`: $\max(\hat{P}_{15\text{m}}, 0.90\hat{P}_{30\text{m}}, 0.60\hat{P}_{60\text{m}}) \ge 0.35$
5. **Natural vs. Synthetic Sensor Fault Separation**:
   - **Natural (`0%` synthetic)**: Unmodified `AZT1D` streams, naturally occurring high-roughness windows (`RMS(Δ²G) >= 15 mg/dL`), naturally occurring rapid compression-like V-dips (`20m drop <= -20 mg/dL`, low insulin, `+30m rebound >= +15 mg/dL`), and windows immediately following real telemetry gaps (`dt > 6.5 min`).
   - **Synthetically Superimposed (`synthetic_fault_superimposed = True`)**: `15m`/`30m` LOCF dropouts, `15 mg/dL` spike noise, `-25`/`-40 mg/dL` PISA compression dips, and continuous nocturnal PISA (`1.8/night`, `35 mg/dL`) / `15m` dropout streams.
