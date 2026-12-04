# Generatie `v2` Verbetercyclus (`TDD`-Adaptief + Fysica-Poort + Fout-Quarantaine) & Onaangeroerde Externe Validatie op `HUPA-UCM (2024)`

> [!IMPORTANT]
> **Pre-Klinische Veiligheidsgrens (`clinical_use=False`, `medical_device=False`) & Methodologische Scheiding:**
> - De oorspronkelijke `v1` externe validatiebundel op `AZT1D` (`results/azt1d_external_validation/`) is **100% ongewijzigd en onveranderlijk bewaard**.
> - Omdat Generatie `v2` is ontworpen om drie in `v1` ontdekte knelpunten op te lossen (zonder neurale hertraining, met alle drempels uit `OhioT1DM`), geldt `AZT1D` voor `v2` als **Post-`v1` Diagnostisch Cohort** ([results/azt1d_v2_diagnostic_comparison/](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/results/azt1d_v2_diagnostic_comparison/artifact_manifest.json)) en geldt het nieuw toegevoegde Europese **HUPA-UCM (`2024`, `CC BY 4.0`, DOI `10.17632/3hbcscwz44.1`)** cohort als **volledig onaangeroerd derde extern confirmatief validatiecohort** ([results/hupa_ucm_external_validation/](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/results/hupa_ucm_external_validation/artifact_manifest.json), protocol-SHA-256 `2cd74ed30c4a71d6…` vastgelegd vóór enige inferentie).

---

## 1. Drie Concrete `v2`-Verbeteringen (`Python` + Bare-Metal `#![no_std]` Rust `Cortex-M4F`)

Geïmplementeerd en getest in [tdd_adaptive_v2.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/models/tdd_adaptive_v2.py) en [tdd_adaptive_v2.rs](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/src/tdd_adaptive_v2.rs) (`6/6` Rust tests geslaagd + `thumbv7em-none-eabihf` `Cortex-M4F` check `PASS`):

1. **`CausalTDDAdaptiveExogenousScaler` (`16 bytes` MCU-SRAM = `4 × f32`, `0` lookahead)**:
   - Houdt per patiënt causaal het voortschrijdend tweede moment $s_k^2(t^-)$ bij van `[iob_units, insulin_activity, cob_grams, carb_ra]` ($\eta = 0{,}0025 \approx 33\text{ u}$), geïnitialiseerd op de bevroren `OhioT1DM` momenten $\mu_{0,k}^2 + \sigma_{0,k}^2$.
   - Past homothetische `ISF/TDD`-schaling $\rho_k(t^-) = \text{clip}(\sqrt{s_k^2(t^-)/s_{0,k}^2}, 1{,}0, 10{,}0)$ toe met een $C^1$-continue knie vanaf $|z|=3{,}0$ naar $\pm 4{,}5\sigma$. Voor patiënten met normale insulinedoses ($\rho_k=1, |z|\le 3$) is de transformatie exact de identiteit.
2. **`HypoPreservingPhysicsGatedV2` (`3.196 bytes` INT8 ROM: `Micro-C12 Std 1.964 B` + `Nano-C8 Fault-KD 1.216 B` + `16 B` poort)**:
   - Routeert causaal naar `Micro-C12 Std INT8` op `~90%–93%` van de schone ticks (behoudt schone MAE én `<70` waarschuwings-recall) en schakelt alleen bij pakketbevriezing (`s_flat`), diffusie-schendende ruwheid (`s_rough`) of plotselinge insuline-inconsistente compressiedips (`s_pisa`) geleidelijk naar `Nano-C8 Fault-KD INT8`.
3. **`FaultSafeOnlineStreamingV2` (`+1.232 bytes` SRAM, fout-gequarantineerde online adaptatie)**:
   - Past de lineaire uitvoerlaag en asymmetrische `CQR`-offsets strikt vertraagd (`target_ts <= origin_ts`) online aan op basis van **geobserveerde CGM**, maar plaatst elke rijpingsstap onder quarantaine zodra `gate_phys >= 0,25` zodat nachtelijke PISA-storingen de kalibratie niet vervuilen.

---

## 2. Forensische Audit & Adapter voor het Derde Cohort: `HUPA-UCM (2024)`

In [hupa_ucm_adapter.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/data/hupa_ucm_adapter.py) ([test_hupa_ucm_adapter.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/tests/forecasting/test_hupa_ucm_adapter.py): `2/2 passed`) zijn drie kritieke eigenschappen uit de ruwe Madrileense ziekenhuisbestanden (`Hospital Universitario Príncipe de Asturias`, `CC BY 4.0`) gedocumenteerd en afgedwongen:
1. **Eenheidsconversie `basal_rate`**: In `HUPAxxxxP.csv` staat `basal_rate` in **`U / 5 min`** (`= U/hr / 12`, geverifieerd tegen de ruwe `Paradigm Veo 754`-exports: `1,30 U/hr -> 0,108333`); exact omgezet met `× 12,0`.
2. **Spaanse koolhydraat-*raciones* (`10 g`) vs. directe grammen**: `21` deelnemers logden Spaanse *raciones* (`× 10 g`), terwijl de `4` Roche-pompexports (`HUPA0002P`, `HUPA0004P`, `HUPA0011P`, `HUPA0022P`) directe grammen bevatten.
3. **Anti-Interpolatielekkage op `15 min` Abbott FreeStyle Libre**: In `HUPA0002P`–`HUPA0028P` zijn 15-minuut FreeStyle-ankers door de auteurs lineair geïnterpoleerd naar 5 minuten (`:05`, `:10`), en bij `HUPA0009P` (`EMPTY` sensorbestand) zijn urenlange gaten rechtlijnig overbrugd tussen vingerprikken (`3.729 / 3.812` rijen). Onze adapter weert alle meerstaps lineaire bruggen (`>= 9` collineaire centra) en dwingt af dat **elke voorspeloorsprong $t_0$, venstergrens $t_0 - 60\text{m}$ én doelhorizon $t_0 + h$ (`+15, +30, +60, +90 min`) uitsluitend op echte, niet-geïnterpoleerde sensorankers valt** (`93.511` zuivere vensters over `24` echte sensorpatiënten; `HUPA0009P` transparant gerapporteerd met `0` echte sensorvensters).

---

## 3. Resultaten Over Drie Onafhankelijke Sensor-/Therapiedomeinen

![Generatie v2 op AZT1D en HUPA-UCM](figures/fig14_v2_tdd_physics_gated_azt1d_and_hupa_ucm.png)

### 3.1 Diagnostische Verificatie op `AZT1D` (`N=25`, `287.358` Vensters — Oplossing `v1`-Knelpunten)

| Meetpunt op `AZT1D` | `Persistence` | `v1 Micro-C12 Std` (`1.964 B`) | `v1 Micro-C12 Fault-KD` (`1.964 B`) | **`v2 TDD + Gated Statisch`** (`3.196 B`) | **`v2 TDD + Gated + Online Quar.`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AZ01` (`131 U/d` hoge TDD) `+60m` MAE** | `21,87` | `20,10` (`z=15,0`) | `20,75` (`z=15,0`) | **`18,04` (`-2,06`, `z=4,4`)** | **`18,03` (`-2,08`)** |
| **`AZ11` (`143 U/d` hoge TDD) `+60m` MAE (`PI90`)** | `32,82` | `31,40` (`83,6%`) | `30,68` (`85,2%`) | **`29,69`** (`84,1%`) | **`29,09` (`90,0%`!)** |
| **Volledig cohort (`N=25`) Clean `+30m` MAE** | `17,04` | `14,06` | `14,42` | **`14,11`** (`22/25 < Fault-KD`) | **`14,05`** (`#1`) |
| **Volledig cohort (`N=25`) Clean `+60m` MAE** | `27,81` | `23,33` | `23,57` | **`23,23`** (`< v1 Std & FKD`) | **`22,96`** (`21/25 < Std`) |
| **Volledig cohort (`N=25`) Clean `+90m` MAE** | `35,29` | `29,49` | `29,53` | **`29,27`** | **`28,73`** (`Hypo MAE 52,5`) |
| **Laagste deelnemer-`PI90` over `N=25` (`+60m`)** | — | `83,59%` | `85,15%` | `84,12%` | **`89,24%`** (`breedte 98,0`) |
| **`PISA -40 mg/dL` (`+30m` MAE)** | `40,90` | `36,13` | `18,59` | **`19,88` (`-16,25` vs `Std`)** | — |
| **Episode Recall `<70` / `<54` (`P >= 0,50`, clean)** | — | `78,7%` / `77,6%` | `49,7%` / `42,8%` | **`66,8%` / `58,6%` (`+17,1%`)** | **`65,4%` / `54,6%`** |
| **Episode Recall `<70` + Nacht-FA (`P >= 0,35`, PISA)** | — | `95,4%` (`0,75/n`) | `81,5%` (`0,36/n`) | **`87,9%` (`0,44/n`, `-41%`)** | **`87,7%` (`0,43/n`)** |

### 3.2 Onaangeroerde Externe Confirmatieve Validatie op `HUPA-UCM` (`N=24` Echte Sensorpatiënten, `93.511` Vensters)

| Horizon / Conditie op `HUPA-UCM` | `Persistence` | `Linear Trend` | `v1 Micro-C12 Std` | `v1 Micro-C12 Fault-KD` | **`v2 TDD + Gated Statisch`** | **`v2 TDD + Gated + Online Quar.`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean `+15m` Pooled MAE (`RMSE`)** | `8,82` (`13,01`) | `8,85` (`15,37`) | `7,33` (`11,96`) | `7,74` (`11,67`) | **`7,33` (`11,43`)** | **`7,29` (`11,40`)** |
| **Clean `+30m` Pooled MAE (`Subj. Gem.`)** | `15,72` (`18,92`) | `18,56` (`20,65`) | `13,76` (`15,07`) | `13,99` (`15,42`) | **`13,57` (`14,91`, `23/24` subj.)** | **`13,43` (`14,84`, `Hypo 12,39`)** |
| **Clean `+60m` Pooled MAE (`Bias`)** | `26,18` (`-0,23`) | `27,68` (`+0,08`) | `23,94` (`+4,42`) | `23,72` (`+1,17`) | **`23,46`** (`+3,88`) | **`22,81` (`-0,09`, `Hypo 28,15`)** |
| **Clean `+90m` Pooled MAE (`PI90`)** | `33,85` | `35,79` | `31,10` (`91,1%`) | `30,63` (`90,4%`) | **`30,70`** (`90,6%`) | **`29,40` (`90,0%`, `Hypo 40,30`)** |
| **Natuurlijke Sensorruwheid (`N2`, `3.224` venst., `+30m`)** | `25,17` | `65,26` | `34,65` | `27,23` | **`25,85` (`-8,80` vs `v1 Std`)** | — |
| **Natuurlijke Spontane V-Dips (`N3`, `669` venst., `+30m` / `+60m`)** | `34,29` / `50,16` | `76,40` / `91,44` | `38,63` / `50,31` | `39,35` / `54,54` | **`35,49` / `45,67` (`#1` neuraal)** | — |
| **Kunstmatige `15m` Dropout (`+30m` MAE)** | `21,39` | `21,39` | `20,29` | `19,23` | **`19,24`** (`PI90 79,3%`) | — |
| **Kunstmatige `PISA -40 mg/dL` (`+30m` MAE)** | `40,93` | `71,28` | `32,24` | `16,50` | **`17,63` (`24/24 < Std`, `p=8,3e-7`)** | — |

- **Gepaarde statistische toetsing op `HUPA-UCM` (`N=24`; alle `23/23` deelnemers met `>1` venster verbeterd!)**:
  - `v2_static` vs. `Persistence` (`+30m`): gemiddeld **`-4,01 mg/dL`** (`BCa 95% CI [-8,36; -2,67]`, `Holm p = 2,98e-6`).
  - `v2_static` vs. `v1_fault_kd` (`+30m`): gemiddeld **`-0,51 mg/dL`** (`23/24` deelnemers verbeterd, `Holm p = 4,90e-5`).
  - `v2_static` vs. `Persistence` (`+60m`): gemiddeld **`-5,61 mg/dL`** (`BCa 95% CI [-12,42; -3,46]`, `Holm p = 1,19e-5`).
  - `v2_static` vs. `v1_micro_std` onder `PISA -40 mg/dL` (`+30m`): **`-14,02 mg/dL`** (`24/24` deelnemers verbeterd, `Holm p = 8,34e-7`).
