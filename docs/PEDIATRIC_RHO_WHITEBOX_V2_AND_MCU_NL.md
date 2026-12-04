# Vervolgvalidatie Generatie `v2`: Pediatrische/Lage-TDD Schaling (`rho_min = 0.40`), `WhiteBoxAIDPumpAlgorithm` Causale Guard & Multi-ISA Bare-Metal MCU Audit

> **Veiligheidsgrens:** `clinical_use = False`, `medical_device = False`. Alle modellen, pompregels en firmware-implementaties zijn uitsluitend bedoeld voor preklinisch wetenschappelijk onderzoek en *in-silico* simulatie.

## 1. Overzicht en Pre-Registratie

Alle evaluaties in deze vervolgstudie zijn uitgevoerd onder het vooraf vergrendelde protocol [preregistered_protocol.json](file:///C:/Users/runeb/Documents/IINTS/IINTS-SDK/results/pediatric_rho_and_whitebox_v2_validation/preregistered_protocol.json) (`SHA-256 = ee907b8c3b5cf321bef3660073c2607b20eba87f4119233ac83dbfca6a14253c`) zonder enige hertraining of gewichtsverandering aan de bevroren `OhioT1DM` Ronde-8 INT8-checkpoints (`3.196 B` totaal).

## 2. Studie 1 — Pediatrische & Lage-TDD Ondergrens (`rho_min = 0.40` + `t=0` Basaal-Prior)

- **Implementatie (`0 B` extra SRAM):** Uitgebreid over Python ([tdd_adaptive_v2.py](file:///C:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/models/tdd_adaptive_v2.py), [sdk_bridge.py](file:///C:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/sdk_bridge.py)), `#![no_std]` Rust ([tdd_adaptive_v2.rs](file:///C:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/src/tdd_adaptive_v2.rs), [online_quarantined_v2.rs](file:///C:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/src/online_quarantined_v2.rs)) en freestanding ANSI C99 ([iints_v2_online_quarantined_mcu.h](file:///C:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/c99/iints_v2_online_quarantined_mcu.h)). Standaardwaarde `min_rho = 1.0` behoudt 100% bit-identieke achterwaartse compatibiliteit; alias `v2_pediatric_aware_int8` activeert `min_rho = 0.40` met causale initialisatie uit het op `t = 0` observeerbare pompbasaal (`0.85 U/u` volwassen referentie).
- **Resultaten op `UVA/Padova` (`N = 30`: `10` Child, `10` Adolescent, `10` Adult):**
  - Op `child#001..#010` (`mean TDI = 22.84 U/dag`) daalt de gerealiseerde insulineschaal `rho_IOB` van vastgepind `1.000` naar fysiologisch `0.480`. De gemiddelde fout verbetert bescheiden van `13.46 -> 13.25 mg/dL` op `+30m` (`-0.20 mg/dL`, `p = 0.49`) en `24.74 -> 24.10 mg/dL` op `+60m` (`-0.64 mg/dL`, `p = 0.23`), met de sterkste winst bij kinderen met de laagste dagdosis (`child#001`, `17.5 U/d`: `-1.37 mg/dL` `@30m`, `-2.73 mg/dL` `@60m`, `PI90` `80.8% -> 85.3%`; `child#004`, `19.8 U/d`: `-1.25 mg/dL` `@30m`, `-2.37 mg/dL` `@60m`).
- **Resultaten op `N = 61` reële klinische T1D-deelnemers (`AZT1D` `25` + `HUPA-UCM` `24` + `ShanghaiT1DM` `12`):**
  - Volledig niet-inferieur over alle `61` proefpersonen (`+30m MAE: 13.862 -> 13.878 mg/dL`, `mean_delta = +0.015 mg/dL`, `95% CI [-0.014, +0.045]`, `p = 0.21`), met gerichte winst bij extreem lage-TDD patiënten zoals `HUPA0021P` (`8.9 U/d`: `16.72 -> 16.46 mg/dL` `@30m`, `27.01 -> 26.40 mg/dL` `@60m`) en `HUPA0001P` (`PI90` `77.7% -> 78.7%`).
  - **Wetenschappelijke verklaring:** Hoge-TDD patiënten (`>130 U/d`) vereisen `rho > 1.0` omdat `z_IOB > +14 sigma` niet-lineaire verzadiging veroorzaakt; lage-TDD patiënten blijven daarentegen binnen het gladde lineaire binnengebied van de TCN-stem, waar de `1.232 B` online uitleeskop de patiëntspecifieke helling al grotendeels opvangt.

## 3. Studie 2 — Causale `IINTS v2` Guard in `WhiteBoxAIDPumpAlgorithm`

Door integratie van **Guard A** (actieve PISA-compressie anti-starvation over zowel steile inzet als nadir-plateau), **Guard B** (7-staps post-PISA rebound-quarantaine + demping van Kalman-snelheidsresidu) en **Guard C** (schone `PI90`-ondergrensrem) in [whitebox_aid_pump.py](file:///C:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/core/algorithms/whitebox_aid_pump.py):
- **UVA/Padova Closed-Loop (`N = 30`):**
  - Valse PISA-stops dalen met **`-48.5%` tot `-51.8%`** over alle drie de regelfamilies (`TrajectoryImpulse`: `7.47 -> 3.83`, `p_Holm = 8.8e-6`; `oref1 SMB`: `5.70 -> 2.93`, `p_Holm = 4.1e-5`; `Unified`: `5.53 -> 2.67`, `p_Holm = 4.1e-5`).
  - Valse 30-minuten post-PISA rebound-insuline daalt met **`-59.1%` tot `-76.4%`** (`TrajectoryImpulse`: `1.43 -> 0.58 U`, `p_Holm = 1.1e-5`; `oref1 SMB`: `1.26 -> 0.30 U`, `p_Holm = 1.7e-5`; `Unified`: `1.44 -> 0.40 U`, `p_Holm = 1.7e-5`), terwijl de insulinerespons op de échte onaangekondigde middagsnack volledig behouden blijft (`p = 0.92` / `0.16` / `0.23`).
- **Reële Klinische `ReplayTwin` (`N = 36`: `12 AZT1D` + `12 HUPA-UCM` + `12 ShanghaiT1DM`):**
  - Valse PISA-stops dalen significant over alle drie de families (`p_Holm <= 1.17e-4`), en post-PISA rebound-insuline daalt met **`-39.3%` tot `-54.1%`** (`p_Holm = 1.27e-5` tot `3.26e-5`).
  - **Hypoglykemiereductie & transparante `GRI`-afweging:** Tijd onder `70 mg/dL` (`TBR < 70%`) daalt significant bij zowel `WhiteBox TrajectoryImpulse` (`6.47% -> 6.14%`, `-0.33 pp`, `p = 0.0206`) als `WhiteBox oref1 SMB` (`9.99% -> 9.51%`, `-0.48 pp`, `p = 0.0035`). Omdat Guard C ook buiten storingen conservatief remt bij lage `PI90`-ondergrenzen, verschuift `TIR 70-180%` licht (`-0.49` tot `-0.87 pp`), waardoor de 24-uurs samengestelde `GRI` op `oref1 SMB` neutraal blijft (`49.83 -> 49.82`, `p_Holm = 0.84`) en op `TrajectoryImpulse` licht stijgt (`50.84 -> 51.53`, `+0.69`, `p_Holm = 0.021`).

## 4. Multi-Target Bare-Metal MCU Footprint & Hardware-Benchmarkstatus

Cross-gecompileerde `#![no_std]` release C-ABI statische bibliotheken (`libiints_mcu_glucose_int8.a`, inclusief `v1`, `v2` statisch, `v2` online `4.140 B` SRAM en `DWT`/`rdcycle`-benchmarks):
- **`thumbv7em-none-eabihf` (`ARM Cortex-M4F` — `STM32L4/F4`, `nRF52840`):** `.text = 13.246 B`, `.rodata = 4.676 B`, `.data/.bss = 0 B`, totaal Flash **`17.922 B` (`17,50 KiB`)**.
- **`thumbv8m.main-none-eabihf` (`ARM Cortex-M33F` — `STM32U5/H5`, `nRF5340`):** `.text = 12.802 B`, `.rodata = 4.676 B`, `.data/.bss = 0 B`, totaal Flash **`17.478 B` (`17,07 KiB`)**.
- **`riscv32imac-unknown-none-elf` (`RISC-V` — `ESP32-C3/C6` soft-float):** `.text = 19.518 B`, `.rodata = 4.676 B`, `.data/.bss = 0 B`, totaal Flash **`24.194 B` (`23,63 KiB`)**.
- **Fysieke hardwarestatus:** Er is op deze host momenteel geen fysiek `STM32`-, `nRF52`- of `ESP32`-bord via USB/UART aangesloten (`status = "PENDING_PHYSICAL_BOARD_CONNECTION"`). Zodra een bord wordt aangesloten, meet `iints forecasting mcu-uart-benchmark --port COMx --baud 115200` rechtstreeks de echte `DWT->CYCCNT`- of `esp_cpu_get_cycle_count()`-klokcycli.
