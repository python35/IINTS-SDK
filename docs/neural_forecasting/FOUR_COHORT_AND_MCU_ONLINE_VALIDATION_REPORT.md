# IINTS Generatie `v2` — Bare-Metal `#![no_std]` Online Port, Vierde Externe Cohortvalidatie (`ShanghaiT1DM`) & Echte Fitbit-Inspanningsanalyse (`HUPA-UCM`)

> [!IMPORTANT]
> **Pre-klinische onderzoeksstatus (`clinical_use=False`, `medical_device=False`):**
> Alle modellen, conformele onzekerheidsintervallen en embedded `C99`/Rust-implementaties in dit rapport zijn uitsluitend bedoeld voor reproduceerbaar pre-klinisch algoritme-onderzoek. Geen enkel onderdeel mag worden gebruikt voor medische besluitvorming of automatische insulinedosering. Cross-compilatie naar `thumbv7em-none-eabihf` bewijst geheugenlayout en instructiesetcompatibiliteit, maar vervangt geen fysieke `DWT->CYCCNT` of stroommeting op een aangesloten `STM32`- of `nRF52`-bord (`PENDING_PHYSICAL_BOARD_MEASUREMENT`).

---

## 1. Zero-Heap `#![no_std]` Rust & ANSI C99 Port van `FaultSafeOnlineStreamingV2`

De volledige fout-gequarantineerde online `v2`-pijplijn is zonder enige heap-allocatie (`0 B` `alloc`/`malloc`) geporteerd naar:
- **Bare-metal `#![no_std]` Rust**: [online_quarantined_v2.rs](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/src/online_quarantined_v2.rs) (`#[repr(C)] pub struct OnlineQuarantinedState`)
- **Freestanding ANSI C99**: [iints_v2_online_quarantined_mcu.h](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/c99/iints_v2_online_quarantined_mcu.h) (`iints_v2_online_step_physical_window`)
- **Numerieke pariteits- en veiligheidstest**: [parity_and_safety.rs](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/tests/parity_and_safety.rs) (`7/7 passed`, maximale afwijking `< 0,002 mg/dL` t.o.v. Python over `26` stappen met rijping op `+15/+30/+60/+90 min` én `-38 mg/dL` PISA-quarantaine; geverifieerd op `thumbv7em-none-eabihf` `ARM Cortex-M4F`).

| Geheugenonderdeel (`OnlineQuarantinedState`) | Exacte Grootte | Functie |
| :--- | ---: | :--- |
| Bevroren `INT8` TCN-trunks + fysica-poort (`Flash / .rodata`) | **`3.196 B`** | `Micro-C12 Std` (`1.964 B`) + `Nano-C8 Fault-KD` (`1.216 B`) + poort (`16 B`) |
| `TddExoState` (`4 × f32` causale 2e-moment EMA) | **`16 B`** | Automatische `TDD`-schaling (`[1,0 .. 8,0]`) + $C^1$ `tanh`-knie |
| Mutabele kopgewichten (`w_cur`: `12 × 24 × f32`) + bias (`12 × f32`) + `CQR` (`8 × f32`) | **`1.232 B`** | Geankerde Huber-pinball NLMS + Robbins-Monro `PI90`-kalibratie |
| Circulaire rijpingsringbuffer (`20 × MaturationSlot`, dekt `100 min` @ `5 min`) | **`2.880 B`** | Strikt causale rijping (`origin_sec + h_sec <= current_sec`) voor alle 4 horizons |
| Tellers (`ring_write_idx`, `updates_applied`, `fault_updates_quarantined`) | **`12 B`** | Quarantaineteller wanneer `gate_origin >= 0,25` of `gate_now >= 0,25` |
| **Totale persistente SRAM per patiënt (`0 B` heap)** | **`4.140 B`** | Past ruim binnen `< 2%` van de `256 KiB` SRAM op `nRF52840` |

---

## 2. Onaangeroerde Vierde Cohortvalidatie: Officiële `ShanghaiT1DM` (`2023`, `CC BY 4.0`)

- **Bron & Integriteit**: Zhao et al., *Scientific Data* 10, 35 (2023), DOI `10.1038/s41597-023-01940-7`; Figshare DOI `10.6084/m9.figshare.21600933.v5` (`MD5: 4bfb61cfa506b48155fd9e841ee48e21`, `SHA-256: 59b5f5c4...`).
- **Vooraf vergrendeld protocol**: [preregistered_shanghai_protocol.json](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/results/shanghai_t1dm_external_validation/preregistered_shanghai_protocol.json) (`SHA-256: e8c1fd5f...`) en causale adapter [shanghai_t1dm_adapter.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/data/shanghai_t1dm_adapter.py) (`0,0 ulp` lookahead, getest in [test_shanghai_t1dm_adapter.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/tests/forecasting/test_shanghai_t1dm_adapter.py)).
- **Cohortomvang**: `12` Oost-Aziatische T1D-patiënten (`SH1001`–`SH1012`), `16` niet-overlappende ziekenhuisopnames (`CSII`-pomp, `MDI`-injecties en intraveneuze DKA-opnames), **`15.527` zuivere 15-minuten FreeStyle Libre-ankers (`161,74` patiënt-dagen)** met gewogen Chinese ziekenhuismaaltijden.

### A. Multi-Horizon Prestaties op `ShanghaiT1DM` (`0` hertraining, `0` herkalibratie)

| Horizon | Modelvariant | MAE (`mg/dL`) | RMSE (`mg/dL`) | Bias (`mg/dL`) | `<70` MAE | `PI90`-dekking | Min. Subj. `PI90` | `<70` PR-AUC |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`+15m`** | `Persistence` | `7,74` | `11,11` | `+0,08` | `4,23` | — | — | `0,786` |
| **`+15m`** | `Damped Linear Trend` | `5,40` | `7,74` | `-0,01` | `3,78` | — | — | — |
| **`+15m`** | `v1 Micro-C12 Std INT8` | **`5,16`** | **`7,31`** | `-0,18` | `4,01` | `94,38%` | `90,30%` | **`0,963`** |
| **`+15m`** | `v1 Micro-C12 Fault-KD INT8` | `6,01` | `8,41` | `-0,73` | `5,17` | `94,15%` | `89,35%` | `0,948` |
| **`+15m`** | **`v2 TDD+Physics Static INT8`** | `5,32` | `7,56` | `-0,13` | `4,46` | `94,22%` | `90,11%` | `0,960` |
| **`+15m`** | **`v2 Quarantined Online INT8`** | **`5,28`** | `7,52` | **`-0,12`** | `4,24` | **`91,29%`** | **`90,27%`** | `0,961` |
| **`+30m`** | `Persistence` | `14,56` | `20,83` | `+0,16` | `8,60` | — | — | `0,618` |
| **`+30m`** | `Damped Linear Trend` | `13,03` | `18,73` | `-0,01` | `8,34` | — | — | — |
| **`+30m`** | `v1 Micro-C12 Std INT8` | **`11,18`** | **`15,79`** | `-0,82` | `10,81` | `91,86%` | `87,83%` | **`0,865`** |
| **`+30m`** | `v1 Micro-C12 Fault-KD INT8` | `12,05` | `17,02` | `-2,03` | `11,09` | `92,45%` | `87,10%` | `0,840` |
| **`+30m`** | **`v2 TDD+Physics Static INT8`** | `11,33` | `16,02` | `-0,73` | `11,39` | `91,77%` | `87,98%` | `0,856` |
| **`+30m`** | **`v2 Quarantined Online INT8`** | **`11,19`** | `15,88` | **`-0,58`** | **`10,53`** | **`90,89%`** | **`88,56%`** | `0,858` |
| **`+60m`** | `Persistence` | `25,52` | `36,24` | `+0,28` | `18,39` | — | — | `0,422` |
| **`+60m`** | `v1 Micro-C12 Std INT8` | `21,49` | `29,90` | `-1,82` | `28,52` | `89,88%` | `85,55%` | **`0,670`** |
| **`+60m`** | `v1 Micro-C12 Fault-KD INT8` | `22,16` | `31,02` | `-4,07` | `26,20` | `91,06%` | `86,31%` | `0,654` |
| **`+60m`** | **`v2 Quarantined Online INT8`** | **`21,13`** | **`29,62`** | **`-1,55`** | `26,49` | **`90,73%`** | **`87,43%`** | `0,661` |
| **`+90m`** | `Persistence` | `34,40` | `48,26` | `+0,39` | `29,73` | — | — | `0,318` |
| **`+90m`** | `v1 Micro-C12 Std INT8` | `29,86` | `40,76` | `-2,93` | `43,58` | `88,99%` | `83,82%` | `0,506` |
| **`+90m`** | **`v2 Quarantined Online INT8`** | **`29,01`** | **`39,96`** | **`-2,50`** | **`40,31`** | **`90,71%`** | **`85,79%`** | `0,500` |

- **Gepaarde niet-parametrische toetsen (`N=12` unieke patiënten, exacte `2^{12} = 4.096` sign-flips)**:
  - `v2 Online` vs `Persistence` (`+30m`): **`12/12` deelnemers verbeterd**, `ΔMAE = -3,26 mg/dL`, exacte Wilcoxon `p = 4,88e-4` (`Holm p = 2,93e-3`).
  - `v2 Static` vs `v1 Fault-KD` (`+30m` clean): **`11/12` deelnemers verbeterd**, `ΔMAE = -0,80 mg/dL`, exacte Wilcoxon `p = 9,77e-4` (`Holm p = 2,93e-3`).
  - `v2 Online` vs `v1 Std` onder `PISA -40 mg/dL` (`+30m`): **`12/12` deelnemers verbeterd**, `ΔMAE = -21,26 mg/dL` (`36,83 -> 16,14 mg/dL`), exacte Wilcoxon `p = 4,88e-4` (`Holm p = 2,93e-3`), waarbij `11.695` fout-gecontamineerde updates veilig zijn gequarantineerd.
  - **Echte ziekenhuis-capillaire discordantiesubset (`N4: CGM-vs-CBG MARD >= 20%`, `4.097` vensters, `0%` synthetisch)**: `v2 Online` behaalt de laagste fout op zowel `+30m` (**`9,67 mg/dL`**, bias `+0,25`) als `+60m` (**`18,14 mg/dL`**).

---

## 3. Echte Fitbit-Inspannings- & Hartslag-Stressanalyse (`HUPA-UCM`, `0%` Synthetisch)

Op alle `93.511` zuivere sensorankers van `HUPA-UCM` (`24` deelnemers met `100%` gemeten Fitbit Ionic-hartslag en stappen, volledig causaal gestratificeerd op `[t_0 - 30m, t_0]` zonder enige blik voorbij $t_0$):

| Fysiologisch Fitbit-Stratum (`0%` synthetisch) | Vensters (`Subj.`) | Gem. Stappen / `30m` (`HR`) | `Persistence` `+30/+60m` MAE | `v1 Std` `+30/+60m` MAE (`+60m` Bias) | **`v2 Online` `+30/+60m` MAE (`+60m` Bias)** | `v2 Online` `PI90` (`+30/+60m`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`E0` Rust / Sedentair** | `39.024` (`23`) | `1,9` (`66,1 bpm`) | `10,81` / `18,44` | `9,99` / `17,61` (`+3,68`) | **`9,67` / `16,52`** (**`-0,54`**) | `91,51%` / `92,41%` |
| **`E1` Matig Wandelen** | `13.446` (`24`) | `443,8` (`87,7 bpm`) | `21,43` / `35,32` | `17,98` / `31,18` (`+3,85`) | **`17,78` / `30,27`** (**`-0,06`**) | `85,01%` / `85,59%` |
| **`E2` Intensieve Aerobe Inspanning** | `9.035` (`23`) | `1.274,2` (`100,8 bpm`) | `19,98` / `33,04` | `16,74` / `28,53` (`+2,00`) | **`16,65` / `28,09`** (`-2,50`) | `85,59%` / `86,76%` |
| **`E3` Post-Exercise Herstel (`0–90m`)** | `6.832` (`23`) | `75,2` (`80,6 bpm`) | `18,71` / `30,63` | `15,73` / `27,68` (`+8,09`) | **`15,65` / `26,46`** (**`+3,54`**) | `87,50%` / `87,95%` |

- **Belangrijkste fysiologische bevindingen**:
  1. Tijdens intensieve aerobe inspanning (`E2`) verslaat `v2 Online` zowel `Persistence` (**`22/23` deelnemers verbeterd, `Holm p = 2,38e-6`**) als `Damped Linear Trend` (**`21/23` verbeterd, `Holm p = 2,38e-5`**).
  2. Tijdens de **90 minuten na intensieve inspanning (`E3`, verhoogde insuline-onafhankelijke `GLUT4`-glucoseopname)** overschatten statische insuline-modellen zonder hartslagkanaal de `+60m` glucose met **`+8,09 mg/dL`**. De fout-gequarantineerde online adaptatie reduceert deze post-exercise overschatting met **`56%` (`+8,09 -> +3,54 mg/dL`)** en verlaagt de `+60m` MAE naar **`26,46 mg/dL`**.
  3. **Eerlijke domeinbeperking**: Tijdens actieve beweging (`E1`/`E2`) daalt de `PI90`-dekking licht onder de nominale `90%` (`85,0%–86,8%`) en daalt de strikte `P >= 0,50` `<70`-recall (`43,4%` vs `72,2%` in rust), omdat onaangekondigde spierarbeid niet zichtbaar is in pomp- of maaltijdkanalen.
