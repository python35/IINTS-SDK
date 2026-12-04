# Toekomstvisie, Wetenschappelijke Routekaart & Waterdichte Basis (`IINTS-AF SDK` + `Generatie v2`)

> **Onderzoeks- en veiligheidsgrens (`clinical_use = False`, `medical_device = False`):**
> `IINTS-AF` en alle bijbehorende neurale voorspellers (`Micro-C12`, `Nano-C8`, `Generatie v2`) en witte-doos pompregels zijn uitsluitend bedoeld voor preklinisch wetenschappelijk onderzoek, onderwijs en *in-silico* benchmarking. Gebruik nooit voor echte insulinetoediening of medische besluitvorming.

## 1. De Kernidentiteit van IINTS

IINTS verenigt twee complementaire maar strikt gescheiden wetenschappelijke pijlers:

1. **`IINTS-AF SDK` (Reproduceerbare Closed-Loop & Sensorfout-Infrastructuur):**
   - Mechanistische fysiologie (`19`-toestands Hovorka, Bergman, Custom en `30` UVA/Padova virtuele patiënten via `simglucose`).
   - Standaard interoperabiliteit met het open-source diabetesecosysteem (`OpenAPS oref0/oref1` JSON-protocol, `Nightscout`/`CGMSim`, `Gymnasium` RL en lek-vrije tegenfeitelijke klinische dag-replay via `CalibratedClinicalReplayTwin`).
   - Deterministische veiligheidsbewaking (`IndependentSupervisor`), machine-leesbaar formule-register en cryptografische herkomstborging (`MDMP` / `RO-Crate`).
2. **`Generatie v2` Bare-Metal Edge Forecasting & AID Fault-Quarantine (`3.196 B` INT8 ROM):**
   - Combineert `Micro-C12 Std INT8` (`1.964 B`), `Nano-C8 Fault-KD INT8` (`1.216 B`), de `16 B` causale TDD-schaler (`rho in [0.40, 10.0]` met `t = 0` basaal-prior) en de zero-heap fout-gequarantineerde online uitleeskop (`4.140 B` totale per-patiënt SRAM, `0 B` heap).
   - Extern gevalideerd zonder hertraining over vier onafhankelijke T1D-cohorten (`OhioT1DM`, `AZT1D`, `HUPA-UCM`, `ShanghaiT1DM`; `N = 74` totaal) én gesloten-lus getoetst op `N = 30` UVA/Padova-patiënten en `N = 36` klinische `ReplayTwin`-patiënten (zie [PEDIATRIC_RHO_WHITEBOX_V2_AND_MCU_NL.md](PEDIATRIC_RHO_WHITEBOX_V2_AND_MCU_NL.md)).

## 2. Waterdichte Basis (December 2026 Adversariële Audit)

Alle bekende randgevallen uit de adversariële audit (`P9`, `P8b`, `S2`, `S3`, `C6`, `I7`–`I11`, `M12`) zijn opgelost en vastgepind in [DEFECT_REGISTER_NL.md](DEFECT_REGISTER_NL.md), `tests/core/test_watertight_foundation_audit.py` en `deploy/mcu_nostd/src/online_quarantined_v2.rs`:
- **Volledige `NaN`/`Inf`-immuniteit** in zowel `WhiteBoxAIDPumpAlgorithm` (inclusief eliminatie van de Python `float(nan or fallback)` PLGS-valkuil) als bare-metal `#![no_std]` Rust en freestanding ANSI C99.
- **Tijdstap-invariantie (`dt != 5.0` min)** voor het 55-minuten `Mini-TCN`-venster in zowel `WhiteBoxAIDPumpAlgorithm(v2_guard_enabled=True)` als `SimulatorV2PredictorBridge`.
- **Strikt nul vooruitblik (`0.0` toekomstlek)** op alle `sdk2`-voorspellers, ook bij `t = 0` `NaN`-sensoruitval, korte reeksen (`len < 12`) en vroege evaluatietijdstippen (`eval_origins < 11`).
- **Robuuste externe adapters** voor Dexcom/Nightscout sensorfoutcodes (`sgv < 20`), dubbele `OpenAPS`-tijdstempels, gemengde UTC/naïeve tijdzones in `ReplayTwin`, en niet-ondersteunde inspanningsgebeurtenissen in `simglucose`.

## 3. Strategische Routekaart (Vier Horizonten)

### Horizon 1 — Fysiek Silicium- & Energiebewijs (1–4 weken)
- Aansluiten van fysieke `STM32L4/U5`-, `nRF52840`- en `ESP32-S3/C3`-borden op `iints forecasting mcu-uart-benchmark --port COMx` om echte hardwareklokcycli (`DWT->CYCCNT` / `mcycle`, `p50`/`p99`/`WCET`) en energie per 5-minuten inferentie (`µJ`) te meten ter vervanging van `PENDING_PHYSICAL_BOARD_CONNECTION`.
- Hardware-in-the-Loop (`HIL`) replay tussen `CalibratedClinicalReplayTwin` op de host en de fysieke microcontroller via USB-UART/BLE.

### Horizon 2 — Twee Peer-Reviewed Publicaties (1–3 maanden)
1. **Software-/Benchmarkpaper (*JOSS* / *CMPB*):** Uitbreiden van `paper.md` met de multi-simulator (`Hovorka`/`Bergman`/`simglucose`), `OpenAPS`/`Nightscout`/`Gymnasium`-adapters en `CalibratedClinicalReplayTwin`.
2. **Validatiepaper (*IEEE TBME* / *JDST*):** De 4-cohort externe validatie + closed-loop PISA- en rebound-quarantainestudie van `Generatie v2` (`3.196 B` INT8), aangevuld met de fysieke siliciummetingen uit Horizon 1.

### Horizon 3 — Fysiologische Verdieping & Regeltheorie (3–9 maanden)
- **Multimodale inspannings- en hartslagcontext (`v3-Wearable`):** Optionele wearable-invoer (`HRreserve` / stappen, getoetst op `HUPA-UCM` en `T1DEXI`) met exacte terugval naar `v2` bij afwezige wearable.
- **Meerdaagse niet-stationariteit:** 10–14 daagse CGM-sensorveroudering en meerdaagse insulineresistentiedrift (ziekte, steroïden, cyclus).
- **Sluiten van regeltheoretische punten `C1`–`C3` & Pareto-optimale `Guard C`:** Discrete algebraïsche Riccati-eindkost (`C2`), 2-compartiment maagstoringsmodel (`C3`), en dynamische Control Barrier / conforme risicoweging zodat `TBR < 70%` daalt zónder `TIR`-inruil.
- **Bronverankering regeneratieve module:** Vervangen van de resterende gemarkeerde literatuuraannames in `stem_cell_transplant.py` en `c_peptide.py`.

### Horizon 4 — Formele Verificatie & Preklinische Veiligheidsborging (9–18 maanden)
- Formele SMT-/intervalverificatie van monotoniciteit en begrensdheid op de INT8-kernen, en volledige gevaar-naar-test traceerbaarheid (`ISO 14971` / `IEC 62304`) met ongewijzigd behoud van `clinical_use = False` en `medical_device = False`.
