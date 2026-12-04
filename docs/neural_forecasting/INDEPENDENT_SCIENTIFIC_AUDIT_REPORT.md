# IINTS Neural Forecasting — Interne Methodologische Audit (`OhioT1DM`), Beslissingsregister & MCU-Realiteitscheck

> [!IMPORTANT]
> **Methodologische Status (`Interne Methodologische Audit != Externe Validatie`) & Veiligheidsgrens (`clinical_use=False`, `medical_device=False`):**
> Dit document beschrijft uitsluitend de **interne methodologische en lek-audit op `OhioT1DM` (`N=12`)** en het volledige beslissingsregister (*Adaptive Test-Reuse Ledger*) van alle elf historische `OhioT1DM`-campagnes. Omdat `OhioT1DM` doorheen Studies 1–2 en Rondes 1–9 iteratief is hergebruikt, geldt deze audit **niet** als onafhankelijke externe validatie. De eerste daadwerkelijke **onaangeroerde externe confirmatieve validatie** is afzonderlijk vastgelegd op het officiële **AZT1D (`2025`, `N=25`)** cohort in [AZT1D_EXTERNAL_VALIDATION_REPORT.md](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/docs/neural_forecasting/AZT1D_EXTERNAL_VALIDATION_REPORT.md). Geen enkel model of waarschuwingssignaal in IINTS is klinisch gevalideerd of gekoppeld aan insulinedosering.

---

## 1. Waarom deze Interne Audit Noodzakelijk was (`SHA-256 != Methodologische Onafhankelijkheid`)

Een cryptografisch SHA-256-manifest bewijst uitsluitend dat resultaatbestanden na berekening ongewijzigd zijn gebleven. Het bewijst **niet**:
1. dat invoerfeatures (zoals PK/PD-convoluties of scalers) vrij zijn van subtiele toekomstige informatie (*lookahead leakage*),
2. dat testintervallen zonder post-hoc feedback tot stand komen, of
3. dat de officiële `OhioT1DM`-testset na meerdere ontwerpcycli nog als een onaangeroerde confirmatieve validatieset mag gelden (*adaptive overfitting*, Dwork et al., *Science* 2015).

Daarom is een adversariële regel-voor-regel code- en data-audit uitgevoerd op de bevroren SDK ([test_independent_leakage_audit.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/tests/forecasting/test_independent_leakage_audit.py) en [run_frozen_ohiot1dm_safety_audit.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/scripts/run_frozen_ohiot1dm_safety_audit.py)).

---

## 2. Bevindingen van de Interne Code- & Data-Audit op `OhioT1DM` (`166.533` Rijen)

| Audit-onderdeel | Gevonden status in code | Maatregel & Empirisch Effect op `OhioT1DM` (`N=12`, `166.533` geldige CGM-rijen) |
| :--- | :--- | :--- |
| **1. Chronologische Split- & Embargo-isolatie** (`train_fit -> val_tune -> val_cal -> test`) | **Geen lekkage (`PASS`)** — `windows.py` dwingt per deelnemer $\min(\text{next}.\text{window\_start\_ts}) > \max(\text{prev}.\text{target\_ts}_{90\text{m}})$ af. | Empirisch bevestigd op alle `12/12` deelnemers: minimale embargokloof `5,0 min` voorbij de verste `+90 min` horizon (`0` gedeelde CGM-metingen tussen splits). |
| **2. Scaler-isolatie** (`TrainOnlyStandardScaler` & `MultivariateChannelScaler`) | **Geen lekkage (`PASS`)** — fit uitsluitend op `train_fit` (`X[:, :, 0]` blijft ruwe `mg/dL`). | Adversariële mutatie van `test` met `+9.999` verandert `means_` en `stds_` met exact `0,000000` (`PASS`). |
| **3. Subtiel PK/PD-randgeval A: Bolus-Wizard koolhydraat-deduplicatie (`±20 min`)** | **Subtiel lookahead-randgeval gevonden & hersteld** in `ohio_physiological.py`: symmetrische `abs(t_meal - t_bolus) <= 20 min` onderdrukte een `bwz_carb_input` op $t_0$ wanneer een `<meal>` `(0, +20]` min *later* werd ingevoerd. | Hersteld naar **strikt achterwaartse deduplicatie (`[t - 20m, t]`)**. Veranderde `cob_grams` op `18.843 / 166.533` rijen (`11,31%`). `+30m` MAE van `Micro-C12 Std INT8` bleef **`12,5697 mg/dL`** (`vs. 12,5723`), en `Micro-C12 Fault-KD INT8` verbeterde van `13,1303` naar **`13,0053 mg/dL`**. |
| **4. Subtiel PK/PD-randgeval B: Basale referentie (`tonic_basal_u_hr`)** | **Subtiele scope-uitbreiding gevonden & hersteld**: mediaan werd berekend over heel `*-ws-training.xml` (`train_fit + val`), niet alleen `train_fit` (`85%`). | Beperkt tot `t <= train_fit_cutoff_ns`. Maximale verschuiving in `iob_units` bedroeg `0,186 U` zonder negatief MAE-effect. |
| **5. Voorspelintervallen (`PI90`): Online ACI vs. Statische MCU-Firmware CQR** | **Evaluatieverschil geïdentificeerd**: Python-rondes 6–8 gaven bij foutbenchmarks `y_eval_for_causal_aci=y_true` door, terwijl de C99/Rust MCU-headers **puur statische `val_cal`-offsets (`CQR_LO` / `CQR_HI`, `0` testfeedback)** gebruiken. | In alle vervolg- en externe validaties wordt primair **uitsluitend de firmware-exacte statische `PI90`** (`0` testfeedback) gerapporteerd. |

---

## 3. Volledig Beslissingsregister & Testset-Hergebruik (*Adaptive Test-Reuse Ledger*)

Elke historische ontwerpkeuze op `OhioT1DM` (`N=12`) staat hieronder expliciet geregistreerd:

| Nr. | Campagne / Studie | Genomen model- of evaluatiekeuze | Gebaseerd op eerdere `OhioT1DM` testresultaten? | Methodologische classificatie |
| :---: | :--- | :--- | :---: | :--- |
| `1` | **Studie 1** (`study1_lookback_horizon`) | Vaststellen van `60 min` terugkijkvenster over horizons `+15, +30, +60, +90 min` bij Ridge, GBDT en TCN. | **Nee** (eerste bevroren rooster op echte data) | **Intern Confirmatief** (binnen `OhioT1DM`) |
| `2` | **Studie 2** (`study2_sampling_cadence`) | Vaststellen van `5 min` bemonstering (`L=12`) vs. `10/15 min` subsampling. | **Ja** (`60 min` lookback meegenomen uit Studie 1) | **Intern Exploratief** (`OhioT1DM`) |
| `3` | **Ronde 1** (`round1_conformal_aci`) | Keuze voor causale Mondrian asymmetrische conformele kalibratie + Lag-Safe ACI voor `PI90`. | **Ja** (gebaseerd op heteroscedastische foutstructuur uit Studie 1/2) | **Intern Exploratief** (`OhioT1DM`) |
| `4` | **Ronde 2** (`round2_risk_loss_and_atcn`) | Toevoeging van Kovatchev asymmetrische glykemische risicoweging en `SE`-kanaalaandacht (`Attention-TCN`). | **Ja** (gekozen na inspectie van hypoglykemische fouten in Ronde 1) | **Intern Exploratief** (`OhioT1DM`) |
| `5` | **Ronde 3** (`round3_multivariate_pkpd_ablation`) | Selectie van 6 causale Hovorka/Wilinska `PK/PD` + circadiaanse kanalen (`IOB`, `ins_act`, `COB`, `carb_ra`, `sin`, `cos`). | **Ja** (ablatie vergeleken op dezelfde `N=12` deelnemers) | **Intern Exploratief** (`OhioT1DM`) |
| `6` | **Ronde 4** (`round4_patient_personalization`) | Evaluatie van James-Stein / patiëntspecifieke krimp en subject-level adaptatie. | **Ja** (voortbouwend op Ronde 3 PK/PD-features) | **Intern Exploratief** (`OhioT1DM`) |
| `7` | **Ronde 5** (`round5_real_fault_robustness_and_trt_fp16`) | Ontwerp van realistische CGM-storingsfamilies (`LOCF` dropout, ruis, PISA-compressie) en Jetson `FP16`-export. | **Ja** (kwetsbaarheid van standaard TCN op `OhioT1DM` vastgesteld) | **Intern Exploratief** (`OhioT1DM`) |
| `8` | **Ronde 6** (`round6_quantile_cqr_ohiot1dm`) | Vervanging van Gaussiaanse foutbanden door een monotone niet-kruisende `[Q05, Q50, Q95]` kop + `LagSafeCQR`. | **Ja** (ontworpen om kwantielkalibratie uit Ronde 1/5 te verbeteren) | **Intern Exploratief** (`OhioT1DM`) |
| `9` | **Ronde 7** (`round7_mini_neural_pareto_distillation`) | Pareto-compressie met depthwise-separable TCN + kennisdistillatie naar `Micro-C12` (`1.484p`) en `Nano-C8` (`868p`). | **Ja** (`Teacher-C32` uit Ronde 6 gebruikt als referentie; `2018->2020` split na architectuurkeuze) | **Intern Exploratief** (`OhioT1DM`) |
| `10` | **Ronde 8** (`round8_fault_hardened_int8_mcu`) | **Bevroren eindmodellen**: geankerde sensorfout-distillatie (`Fault-KD`) + `INT8` kwantisatie naar `1.964 B` (`Micro-C12`) en `1.216 B` (`Nano-C8`) C99/Rust MCU-code. | **Ja** (gecombineerd uit Ronde 5 foutaugmentatie + Ronde 7 Pareto-studenten) | **Intern Ontwikkelresultaat -> HIER BEVROREN** |
| `11` | **Ronde 9** (`round9_dual_head_physics_gate_and_episode_replay`) | Dual-head gedeelde backbone (`2.316 B`), fysica-poort (`3.196 B`) en online `INT8`-kopadaptatie (`1.232 B` SRAM). | **Ja** (ontworpen om de `+0,5 mg/dL` clean-afweging uit Ronde 8 te verkleinen) | **Geparkeerd (Prioriteit 4 — Exploratief, buiten bevroren validatie)** |
| `12` | **Interne Audit** (`frozen_validation_audit`) | Herstel achterwaartse `[-20, 0]m` carb-dedup & `train_fit`-only basaal + verificatie chronologische splits op `OhioT1DM`. | **Ja** (zelfde `OhioT1DM`-cohort) | **Interne Methodologische Audit** *(géén externe validatie)* |
| `13` | **Externe Validatie `AZT1D` (`v1`)** (`results/azt1d_external_validation`) | **Single-shot evaluatie** van exact dezelfde bevroren Ronde-8 gewichten (`SHA-256` vastgelegd vóór inferentie), bevroren `OhioT1DM`-scaler, statische `CQR_LO`/`CQR_HI` en vaste alarmregels (`P>=0,50` & `P>=0,35`) op `25/25` `AZT1D`-deelnemers (`0` hertraining, `0` herkalibratie; bundel blijvend ongewijzigd bewaard). | **Nee (`0` aanpassingen op `AZT1D`)** | **Onafhankelijke Externe Confirmatieve Validatie (`v1`)** |
| `14` | **Generatie `v2` Ontwerp & Diagnostiek op `AZT1D`** (`results/azt1d_v2_diagnostic_comparison`) | Causale `16 B` `TDD`-adaptieve exogene schaler + `3.196 B` fysica-gepoorte `Micro-C12 Std` / `Nano-C8 Fault-KD` router + fout-gequarantineerde online adaptatie (`0` hertraining van neurale gewichten; drempels uit `OhioT1DM`). | **Gemotiveerd door `v1` foutanalyse op `AZT1D`** | **Post-`v1` Diagnostische Cross-Cohort Verificatie** |
| `15` | **Externe Validatie `HUPA-UCM` (`v1` & `v2`)** (`results/hupa_ucm_external_validation`) | **Single-shot evaluatie** (protocol `SHA-256: 2cd74ed3…` vergrendeld vóór inferentie) op het derde onafhankelijke klinische cohort **HUPA-UCM (`2024`, `CC BY 4.0`, `N=25`, Abbott FreeStyle Libre `15m` anker-beveiligd)**. | **Nee (`0` aanpassingen op `HUPA-UCM`)** | **Tweede Onafhankelijke Externe Confirmatieve Validatie (`v1` & `v2`)** |
| `16` | **Externe Validatie `ShanghaiT1DM` (`v1` & `v2`)** (`results/shanghai_t1dm_external_validation`) | **Single-shot evaluatie** (protocol `SHA-256: e8c1fd5f…` vergrendeld vóór inferentie) op het vierde onafhankelijke klinische cohort **ShanghaiT1DM (`2023`, `CC BY 4.0`, `N=12` Oost-Aziatische T1D-patiënten, `16` ziekenhuisopnames, `15.527` `15m` FreeStyle Libre-ankers, `0` hertraining/herkalibratie)**. | **Nee (`0` aanpassingen op `ShanghaiT1DM`)** | **Derde Onafhankelijke Externe Confirmatieve Validatie (`v1` & `v2`)** |
| `17` | **Echte Fitbit-Inspanningsaudit op `HUPA-UCM`** (`results/hupa_ucm_exercise_stress_audit`) | **Causale post-hoc stratificatie** (`0%` synthetisch) over gemeten Fitbit Ionic-stappen en hartslag (`E0` rust, `E1` wandelen, `E2` intensief aeroob, `E3` `90m` post-exercise `GLUT4`-herstel) zonder wijziging van modelgewichten of drempels. | **Nee (`0` modelwijzigingen)** | **Externe Fysiologische Inspannings- & Domeinanalyse** |
| `18` | **Terugkoppeling naar de Kern van `IINTS-AF SDK`** (`src/iints/forecasting/sdk_bridge.py` & `results/core_sdk_closed_loop_v2_integration`) | Zelfstandige bundeling van de `3.196 B` `v2`-gewichten in de Python-SDK (`bundled_mcu_v2_weights.py`) en eerste-klas integratie in `Simulator(predictor=...)`, `IndependentSupervisor` en de `iints.sdk2` forecaster-registry (`7` paradigma's), gebenchmarkt op `20` virtuele `Hovorka`/`Bergman`-patiënten (`48u` closed-loop). | **Nee (`0` modelwijzigingen)** | **Kern-SDK Architectuurintegratie & In-Silico Closed-Loop Verificatie** |

---

## 4. Bare-Metal Microcontroller Cross-Compilatie vs. Fysieke Bordmeting (`deploy/mcu_nostd`)

De eerder gerapporteerde `4,70 µs` (`Nano-C8`) en `6,88 µs` (`Micro-C12`) zijn gemeten op de `2,0 GHz` ARM64 Cortex-A78AE processor van de Jetson Orin Nano. Voor statische bare-metal verificatie zijn de `#![no_std]` modules voorzien van `#[repr(C)]` FFI-veilige structs en gecompileerd naar drie `ELF32` MCU-doelen, en is in [`deploy/mcu_nostd/bench_stm32_nrf52/`](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/bench_stm32_nrf52/README_HARDWARE_BENCHMARK.md) een volledige **`DWT->CYCCNT` + `0xA5A5A5A5` stack-watermark benchmark** voorbereid voor fysieke `STM32L4/F4`- en `nRF52840`-borden:

| Doelarchitectuur | Modelvariant | `.text` | `.rodata` | `.bss` / Heap | **Totale Flash** | **Stackframe** | **MAC's / Pass** | Status Fysieke Latentie & Energie |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **ARM Cortex-M4F** (`thumbv7em-none-eabihf` · `STM32L4` / `nRF52840`) | **`Nano-C8 INT8`** | `3.990 B` | `1.946 B` | `0 B` / `0 B` | **`5.936 B`** | **`2.656 B`** | `5.792` | `PENDING_PHYSICAL_BOARD_MEASUREMENT` *(statische compilatie != hardwarebewijs)* |
| **ARM Cortex-M4F** (`thumbv7em-none-eabihf` · `STM32L4` / `nRF52840`) | **`Micro-C12 INT8`** | `3.994 B` | `2.872 B` | `0 B` / `0 B` | **`6.866 B`** | **`3.648 B`** | `10.992` | `PENDING_PHYSICAL_BOARD_MEASUREMENT` *(statische compilatie != hardwarebewijs)* |
| **ARM Cortex-M33** (`thumbv8m.main-none-eabihf` · `STM32U5` / `nRF5340`) | **`Nano-C8` / `Micro-C12`** | `3.868` / `3.872 B` | `1.962` / `2.888 B` | `0 B` / `0 B` | **`5.830` / `6.760 B`** | `2,59` / `3,56 KiB` | `5.792` / `10.992` | `PENDING_PHYSICAL_BOARD_MEASUREMENT` |
| **32-bit RISC-V zonder FPU** (`riscv32imac-unknown-none-elf` · `ESP32-C3/C6`) | **`Nano-C8` / `Micro-C12`** | `6.146` / `6.182 B` | `1.834` / `2.760 B` | `0 B` / `0 B` | **`7.980` / `8.942 B`** | `~2,8` / `~3,8 KiB` | `5.792` / `10.992` | `PENDING_PHYSICAL_BOARD_MEASUREMENT` |
| **ARM Cortex-M4F** (`thumbv7em-none-eabihf` · `#![no_std]` Rust & ANSI C99) | **`online_quarantined_v2`** (`3.196 B` INT8 ROM) | *gecompileerd zonder heap* | `3.196 B` model-ROM | **`4.140 B`** statische patiëntstatus (`16 B` TDD + `1.232 B` kop/CQR + `2.880 B` 20-slot ring + `12 B` tellers, `0 B` heap) | **`~12,4 KiB`** | `~4,1 KiB` | `10.992` + `288/h` | `PENDING_PHYSICAL_BOARD_MEASUREMENT` |
