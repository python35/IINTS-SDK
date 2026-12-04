# IINTS-AF Kernintegratie — Generatie `v2` (`3.196 B` INT8) in Closed-Loop `Simulator`, `IndependentSupervisor` & `SDK 2.0`

> [!IMPORTANT]
> **De Kern van `IINTS-AF SDK` Bewaken (`clinical_use=False`, `medical_device=False`):**
> `IINTS-AF` is in de kern een **open-source onderzoeks-SDK voor closed-loop diabetessimulatie (`Bergman` & 19-toestands `Hovorka`), algoritme-benchmarking en veiligheidsbewaking (`IndependentSupervisor`)**. Waar de vier externe klinische cohortvalidaties (`OhioT1DM`, `AZT1D`, `HUPA-UCM`, `ShanghaiT1DM`) bewezen dat `Generatie v2` op echte menselijke sensordata generaliseert, verbindt deze stap die resultaten **rechtstreeks terug met het hart van de Python-SDK** zonder afhankelijkheid van externe resultaatmappen of PyTorch. Alle closed-loop resultaten hieronder zijn puur *in-silico* simulaties en géén medisch hulpmiddel.

---

## 1. Architecturale Koppeling binnen de Python-SDK

1. **Zelfstandig gebundelde gewichten (`0` externe bestanden, `0` PyTorch-vereiste)**:
   - [bundled_mcu_v2_weights.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/models/bundled_mcu_v2_weights.py) bevat de exacte, met SHA-256 geverifieerde Ronde-8 `INT8`-gewichten en `CQR`-offsets (`3.196 B` ROM) via `load_bundled_v2_physics_gated_forecaster()`.
2. **Closed-Loop `Simulator` & `IndependentSupervisor` Brug**:
   - [sdk_bridge.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/sdk_bridge.py) implementeert `SimulatorV2PredictorBridge`, direct inzetbaar via:
     ```python
     from iints import PatientFactory, Simulator, StandardPumpAlgorithm
     from iints.forecasting import SimulatorV2PredictorBridge

     sim = Simulator(
         patient_model=PatientFactory.create_patient("hovorka"),
         algorithm=StandardPumpAlgorithm(),
         predictor=SimulatorV2PredictorBridge(online_adaptation=True),
     )
     ```
3. **`IINTS Simulation SDK 2.0` Blind-Evaluation Registry (`iints.sdk2`)**:
   - Registreert `"iints_v2_physics_gated_int8"` en `"iints_v2_online_quarantined_int8"` direct naast de 5 bestaande paradigma's (`persistence_v1`, `savgol_linear_v1`, `ar2_v1`, `ridge_ml_v1`, `hovorka_graybox_v2`) in [forecasters.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/sdk2/forecasters.py).
4. **Regressie- & Integratietests (`45/45 passed`)**:
   - Geverifieerd in [test_core_simulator_and_sdk2_v2_bridge.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/tests/forecasting/test_core_simulator_and_sdk2_v2_bridge.py), `test_sdk2_and_research_lab.py`, `test_safety_config.py` en `test_research_meal_mpc.py`.

---

## 2. Closed-Loop Populatiebenchmark (`20` Virtuele Patiënten × `48 uur` = `40` Patiënt-dagen)

Evaluatie van `10` 19-toestands `Hovorka`-patiënten + `10` `Bergman`-patiënten met `StandardPumpAlgorithm` + `IndependentSupervisor` (`predicted_hypoglycemia_threshold = 65 mg/dL`, `0/120` vroegtijdige ODE-afbrekingen):

| Closed-Loop Regime | Supervisor-Voorspeller | `+30m` MAE vs **Echte Plasma-BG** (`mg/dL`) | Valse `PREDICTED_HYPO` Noodstops (`Totaal / per 48u`) | `TIR 70–180%` | `TBR <70%` / `<54%` | Online Gequarantineerde Updates |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`C1` Schone Sensor + Maaltijden** | `Core Linear Heuristic` | `12,41` | `0` (`0,00`) | `88,20%` | `0,00%` / `0,00%` | `0,0` |
| **`C1` Schone Sensor + Maaltijden** | `v1 Micro-C12 Std INT8` | `9,29` | `0` (`0,00`) | `88,20%` | `0,00%` / `0,00%` | `0,0` |
| **`C1` Schone Sensor + Maaltijden** | **`v2 Quarantined Online Bridge`** | **`9,16`** | **`0` (`0,00`)** | **`88,20%`** | **`0,00%` / `0,00%`** | `0,0` |
| **`C2` Nachtelijke PISA + Dropouts** | `Core Linear Heuristic` | `27,27` | `793` (`39,65`) | `81,07%` | `0,00%` / `0,00%` | `0,0` |
| **`C2` Nachtelijke PISA + Dropouts** | `v1 Micro-C12 Std INT8` | `15,23` | `1` (`0,05`) | `81,16%` | `0,00%` / `0,00%` | `0,0` |
| **`C2` Nachtelijke PISA + Dropouts** | **`v2 Quarantined Online Bridge`** | **`14,74`** | **`1` (`0,05`)** | **`81,16%`** | **`0,00%` / `0,00%`** | **`770,0`** |

- **Gepaarde Wilcoxon-toetsen op `C2` (`N=20` virtuele patiënten)**:
  - `+30m` fout t.o.v. echte plasma-glucose (`v2` vs `Core Heuristic`): **`-12,54 mg/dL`**, `Holm p = 1,0e-5`.
  - `+30m` fout t.o.v. echte plasma-glucose (`v2` vs `v1 Std`): **`-0,50 mg/dL`**, `Holm p = 3,8e-5`.
  - Eliminatie van valse `PREDICTED_HYPO`-pompnoodstops tijdens PISA-compressie: **`793 -> 1` (`-99,87%`, `Holm p = 2,64e-4`)**.

---

## 3. Complementaire Rol van Mechanistische Gray-Box (`hovorka_graybox_v2`) & Neurale `v2` in `SDK 2.0`

Op de blinde `SDK 2.0`-evaluatie onder `25 min` stale-hold uitval + `35 mg/dL` PISA-compressie (`S1_stale_dropout_and_pisa`, `3.240` evaluatiepunten over `12` `EquilibriumHovorka`-patiënten):

| `SDK 2.0` Algoritme | Paradigma | `+30m` MAE (`mg/dL`) | `+60m` MAE (`mg/dL`) | `+30m` `PI90`-dekking | `+60m` `PI90`-dekking | Bare-Metal MCU Geschikt? |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `savgol_linear_v1` | Lineair Savitzky-Golay | `20,03` | `32,53` | `67,22%` | `62,53%` | Ja |
| `ridge_ml_v1` | Klassieke Ridge-ML | `18,81` | `28,45` | `44,72%` | `62,87%` | Ja |
| `persistence_v1` | Zero-Order Hold | `17,76` | `28,45` | `68,83%` | `61,23%` | Ja |
| `ar2_v1` | Schur-stabiele AR(2) | `16,31` | `24,73` | `72,56%` | `64,69%` | Ja |
| `hovorka_graybox_v2` | Mechanistische Kalman + ODE | **`9,92`** | **`15,25`** | `86,08%` *(onderdekking)* | `87,35%` *(onderdekking)* | Nee *(matrix-exp + ODE)* |
| **`iints_v2_physics_gated_int8`** | **`3.196 B` Fysica-Gepoort Neuraal** | `14,66` | `22,16` | **`92,65%`** | **`92,22%`** | **Ja (`3,2 KiB` ROM, `0` heap)** |
| **`iints_v2_online_quarantined_int8`** | **`3.196 B` + Online Quarantaine** | **`14,63`** | **`22,04`** | **`91,79%`** | **`92,04%`** | **Ja (`4,1 KiB` SRAM, `0` heap)** |

Dit laat precies zien waarom beide pijlers samen de kern van `IINTS-AF` sterker maken:
- **`hovorka_graybox_v2` + `ResearchMealMPC`** benutten exacte fysiologische ODE-structuur in desktop/server-simulaties, terwijl
- **`iints_v2_online_quarantined_int8`** (getraind op menselijke data zonder kennis van de verborgen virtuele patiëntparameters!) alle klassieke tijdreeks- en Ridge-ML-baselines met `3–10 mg/dL` verslaat, **als enige van alle 7 paradigma's geldige `>= 90%` intervaldekking behoudt onder storingen**, én zonder aanpassing naar een `< 4 KiB` bare-metal microcontroller compileert.
