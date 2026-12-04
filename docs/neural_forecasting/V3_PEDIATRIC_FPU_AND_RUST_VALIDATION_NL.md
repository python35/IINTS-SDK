# Generatie `v3` Validatierapport: Pediatrische Schaling, `#![no_std]` Rust `EvolvedV3` & Warsaw-Hovorka Dual-Wave

> **Onderzoeksgrens:** `clinical_use = False`, `medical_device = False`. Uitsluitend bestemd voor preklinisch in-silico onderzoek en algoritme-evaluatie.

## 1. Kernonderdelen van `WhiteBoxAIDPumpAlgorithm.from_preset("nextgen_v3")`

1. **Pediatrische Basaal/ISF-Schaling (`pediatric_basal_scaling=True`):**
   Homothetische schalingsfactor $\rho_{\mathrm{ped}} \in [0.12, 1.0]$ op eenheids-afhankelijke regelparameters (`kp`, `r_insulin / rho_ped^2`, `max_step_u`, `iob_ceiling`, auto-correctielimieten) en peuter cold-start prior (`v2_min_rho = 0.15` bij `basal < 0.55 U/hr`). Exact neutraal voor volwassenen ($\rho_{\mathrm{ped}} = 1.0$).
2. **AlphaEvolve Regime-Fusie & `evolved_v3` Eerste-Staps PISA-Onset Gate:**
   Geëvolueerde convexe wetfusie (`evolved_regime_fusion=True`) gekoppeld aan `HypoPreservingPhysicsGatedV2(gate_mode="evolved_v3")` en de identieke bare-metal `#![no_std]` Rust-implementatie (`GateMode::EvolvedV3`, `TODDLER_PEDAP_MIN_RHO = 0.15`, C-ABI `iints_rust_v3_evolved_static_predict`).
3. **Warsaw-Hovorka Vet/Eiwit Dual-Wave (`enable_fpu_dual_wave=True`):**
   Optionele `protein_intake` en `fat_intake` in `AlgorithmInput`, `MealObserver` en `ResearchMealMPC`, met gesplitste maaltijdbolus ($\alpha_{\mathrm{fast}}$) en viervoudig beveiligde vertraagde afgiftepool.

## 2. Samenvatting Validatieresultaten

### A. FDA-geaccepteerde `UVa/Padova` 30-VP Gesloten-Lus Benchmark (`run_pediatric_fpu_and_rust_v3_validation.py`)
- **Kinderen (`N = 10`):** `TIR (70–180)` stijgt van `57.19%` naar **`76.22%`** (`+19.03%`, Wilcoxon $p = 0.0117$); `TBR <70` daalt van `28.02%` naar **`9.24%`** (`-18.78%`, $p = 0.0078$); ernstige hypo `<54 mg/dL` daalt van `16.77%` naar **`2.29%`** (`-14.48%`).
- **Adolescenten (`N = 10`):** `TIR` stijgt van `84.13%` naar **`92.15%`** (`+8.02%`); `TBR <70` daalt van `9.03%` naar **`0.97%`** (`<54 mg/dL`: `0.00%`).
- **Volwassenen (`N = 10`):** `TIR = 98.06%`, `TBR <70 = 0.00%`, `TBR <54 = 0.00%` (`0.00%` afwijking t.o.v. ongeschaald dankzij $\rho_{\mathrm{ped}} = 1.0$).
- **Volledig Cohort (`N = 30`):** `TIR` stijgt van `79.71%` naar **`88.81%`** (`+9.10%`, $p = 0.0011$); `TBR <70` zakt van `12.35%` naar **`3.40%`** (`<4%` internationale consensusdrempel, $p = 0.00098$); `GRI` daalt van `35.90` naar **`16.44`** ($p = 0.00072$).

### B. `#![no_std]` Embedded Rust Firmware Pariteit (`deploy/mcu_nostd`)
- `cargo test`: `12/12` tests geslaagd (`exit code = 0`).
- Numerieke `f32`-pariteit tussen Python en `#![no_std]` Rust over `200` vensters: `max_abs_diff = 0.0` (`< 1e-5`).

### C. Warsaw-Hovorka Dual-Wave Benchmark (`N = 12` VPs, `65 g` CHO + `35 g` Eiwit + `52 g` Vet)
- **Late `3–8u` Hyperglykemie (`TAR >180 mg/dL`):** daalt van `38.58%` naar **`29.32%`** (`-9.26%`, 95% BI `[-14.20%, -4.48%]`, Wilcoxon $p = 0.0156$).
- **Glycemia Risk Index (`GRI`):** daalt van `35.42` naar **`27.64`** (`-7.78`, 95% BI `[-16.25, -0.49]`).
- **Hypoglykemie (`<70 mg/dL`):** **`0.00%`** op alle `12/12` virtuele patiënten.

Zie figuren:
- `docs/neural_forecasting/figures/fig22_multimodal_clinical_and_closed_loop_evolve.png`
- `docs/neural_forecasting/figures/fig23_pediatric_scaling_fpu_dualwave_and_rust_v3.png`
