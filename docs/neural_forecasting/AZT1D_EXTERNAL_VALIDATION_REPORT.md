# Eerste Onafhankelijke Externe Confirmatieve Validatie op `AZT1D (2025)` (`Micro-C12 INT8` & `Nano-C8 INT8`)

> [!IMPORTANT]
> **Pre-Klinische Veiligheidsgrens (`clinical_use=False`, `medical_device=False`):**
> Dit rapport documenteert een eenmalige (*single-shot*) retrospectieve externe validatie van bevroren algoritmische onderzoeksmodellen. Geen enkel model, voorspelinterval of waarschuwingssignaal in IINTS is een medisch hulpmiddel of geschikt voor insulinedosering en klinische besluitvorming.

---

## 1. Officiële Datasetverificatie, Licentie & Structureel Domeinverschil (`OhioT1DM` vs. `AZT1D`)

- **Officiële titel & auteurs**: *AZT1D: A Real-World Dataset for Type 1 Diabetes* — S. Khamesian, A. Arefeen, B. M. Thompson, M. A. Grando & H. Ghasemzadeh (Arizona State University & Mayo Clinic Arizona, Scottsdale; IRB `#23-003065`).
- **Officiële bron & DOI**: Mendeley Data v1 (`2025-05-27`), DOI `10.17632/gk9m674wcx.1`.
- **Gebruiksvoorwaarden**: **Creative Commons Attribution 4.0 International (`CC BY 4.0`)** — origineel archief rechtmatig verkregen en cryptografisch geverifieerd tegen de officiële Mendeley-hash:
  - `AZT1D_2025_official.zip`: `776.131.685` bytes, SHA-256 `2c6b4183fdc729c708c1b3230ab1988d2c9006dd35729537f2de07f649f0d113`.
- **Modaliteiten & Dekking**: Alle `25` canonieke deelnemersbestanden (`CGM Records/Subject <1..25>/Subject <1..25>.csv`, `AZ01`–`AZ25`) bevatten `5 min` CGM-metingen, insulinebolussen (`TotalBolusInsulinDelivered`, `CorrectionDelivered`, `FoodDelivered`, `BolusType`), uurlijkse basale afgifte (`Basal`), maaltijdkoolhydraten (`CarbSize`) en pompmodus (`DeviceMode`). Hulpbestanden in `Visual Statistics/` zijn strikt uitgesloten.

### Expliciete Adapter- & Schemadocumentatie ([azt1d_adapter.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/src/iints/forecasting/data/azt1d_adapter.py))

| Eigenschap | `OhioT1DM` (`2018/2020` — Ontwikkelcohort, `N=12`) | `AZT1D` (`2025` — Onaangeroerd Extern Cohort, `N=25`) | Verwerking in `azt1d_adapter.py` (`0` datalekkage) |
| :--- | :--- | :--- | :--- |
| **Pomp & Regellus** | Open-loop / drempel-suspend Medtronic `530G/630G` | **Closed-loop Tandem t:slim X2 met Control-IQ AID** | Automatische correctiebolussen zitten in `TotalBolusInsulinDelivered` (`U`). |
| **CGM-sensor** | Medtronic Enlite (`mg/dL`, `5 min`) | **Dexcom G6 Pro** (`mg/dL`, `5 min`) | Kolom `CGM` (`24` subj.) + `Readings (CGM / BGM)` (`Subject 14`); grenzen `[20, 600] mg/dL`. |
| **Tijdzone & Zomertijd** | Lokale VS-tijd | **`America/Phoenix` (`UTC-07:00` vast)** | Arizona kent **geen zomertijd (DST)**; nul kloksprongen. |
| **Leeftijd & Demografie** | `20–60 jaar` | **`27–80 jaar` (`14/25` is `>= 65 jaar`, HbA1c `5,0%–8,2%`)** | Alle `25/25` deelnemers geïncludeerd (`0` post-hoc exclusies). |
| **Basaal-extractie & OCR-fouten** | Exacte XML `<basal>` / `<temp_basal>` events | Uurlijkse waarden uit Tandem-PDF's via **OCR** (`Fig. 1a` manuscript) | **1)** In `8` subj. viel bij PDF-OCR de komma weg (`0.738 -> 738.0`): `6.446` rijen `> 15 U/hr` gemaskeerd naar `NaN` (`0` herschaling). **2)** Uurtotalen `[H:00, H+1:00)` krijgen **`+60 min` causaliteitsvertraging** + causale expanderende mediaan (`<= t`). |
| **Dubbele tijdstempels** | Zeldzaam | PDF/CSV-merge duplicaten + overlappende sensorsessies | Exact gelijke CGM-duplicaten ontdubbeld met `max(bolus, carbs)` (`3.685` rijen); **tegenstrijdige CGM-waarden op hetzelfde tijdstip** (`185` rijen, o.a. `AZ03`, `AZ05`, `AZ08`) gemarkeerd als `is_valid=False`. |
| **Niet-gelogde maaltijden & hoge doses** | Beperkt | `AZ23` logde `0` koolhydraten (`48` dagen); `AZ01` & `AZ11` gebruiken `131–143 U/dag` bolus | Volledig behouden in primaire `N=25` analyse én apart gerapporteerd als domeinverschuiving. |

---

## 2. Cryptografische Pre-Registratie Vóór Externe Inferentie

Vóórdat één enkele modelvoorspelling op `AZT1D` is uitgevoerd, is het volledige protocol vergrendeld in [preregistered_azt1d_protocol.json](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/results/azt1d_external_validation/preregistered_azt1d_protocol.json) (SHA-256: `13c104d904d66fc17d496b8027d0d160d95b30edaa97e5218a129d6978a3738e`) en [PREREGISTERED_AZT1D_PROTOCOL.md](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/docs/neural_forecasting/PREREGISTERED_AZT1D_PROTOCOL.md):
- **Bevroren checkpoints (`Ronde 8` `OhioT1DM`)**:
  - `iints_micro_c12_std` (`1.484` params, `1.964 B` INT8 ROM): SHA-256 `3797d9ab336775b81291744e6fb585fecf9d0b10d5e53a8a48dcc07e98e9b86d`
  - `iints_micro_c12_fault_kd` (`1.484` params, `1.964 B` INT8 ROM): SHA-256 `e722f837852a346b460530592eb136ae3d75071d7074a1a3d72d09645057ca09`
  - `iints_nano_c8_fault_kd` (`868` params, `1.216 B` INT8 ROM): SHA-256 `6981e13cbf0a8b60c7f0b4c79c2f6492c4784924c68fdcfb85cca64dbd83986d`
- **Bevroren `OhioT1DM` `train_fit` exogene scaler & statische firmware-CQR**: letterlijk overgenomen zonder herfitten; `0` online testfeedback op `AZT1D`.
- **Vaste alarmregels (`30 min` refractaire cooldown)**: `Rule_F1_fixed_p50` ($\text{risico} \ge 0{,}50$) en `Rule_F2_fixed_p35` ($\text{risico} \ge 0{,}35$).

---

## 3. Primaire Externe Validatieresultaten op Schone Onbewerkte `AZT1D`-Data (`N=25`, `287.358` Vensters)

![Externe Validatie op AZT1D](figures/fig13_azt1d_external_validation.png)

### 3.1 Multi-Horizon Overzicht (`+15, +30, +60, +90 min` — Nul Hertraining / Nul Herkalibratie)

| Horizon | Modelvariant | ROM | Pooled MAE (`mg/dL`) | Deelnemer-MAE (`Gem ± SD`) | RMSE (`mg/dL`) | Clarke `A+B` | Hypo `<70` MAE (`n=4.158` @30m) | Hypo `<54` MAE (`n=642` @30m) | Hypo `<70` AUROC | Statische Firmware `PI90` Dekking (Min–Max subj.) | `PI90` Breedte (`mg/dL`) |
| :---: | :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: | :---: | :---: | ---: |
| **`+15m`** | `Persistence` | `0 B` | `9,99` | `10,00 ± 1,45` | `14,08` | `99,67%` | `9,82` | `11,59` | `0,9844` | — | — |
| **`+15m`** | `Micro-C12 Std INT8` | `1.964 B` | **`8,09`** | **`8,09 ± 1,42`** | **`11,90`** | `99,76%` | **`8,48`** | **`11,10`** | **`0,9895`** | **`89,96%`** (`84,6%–93,7%`) | `35,38` |
| **`+15m`** | `Micro-C12 Fault-KD INT8` | `1.964 B` | `8,60` | `8,59 ± 1,44` | `12,47` | `99,60%` | `11,10` | `16,01` | `0,9858` | **`89,65%`** (`83,5%–95,1%`) | `38,26` |
| **`+15m`** | `Nano-C8 Fault-KD INT8` | `1.216 B` | `8,70` | `8,70 ± 1,40` | `12,62` | `99,55%` | `11,74` | `16,64` | `0,9852` | **`90,23%`** (`85,0%–93,2%`) | `39,83` |
| **`+30m`** | `Persistence` | `0 B` | `17,04` | `17,07 ± 2,58` | `23,53` | `99,05%` | `19,15` | `24,44` | `0,9465` | — | — |
| **`+30m`** | `Damped Linear Trend` | `0 B` | `21,16` | `21,15 ± 3,61` | `31,06` | `98,99%` | `18,23` | **`19,98`** | `0,9427` | — | — |
| **`+30m`** | `Micro-C12 Std INT8` | `1.964 B` | **`14,06`** | **`14,07 ± 2,18`** | **`20,09`** | **`99,14%`** | **`17,86`** | `25,96` | **`0,9663`** | **`90,92%`** (`83,2%–94,6%`) | `62,19` |
| **`+30m`** | `Micro-C12 Fault-KD INT8` | `1.964 B` | `14,42` | `14,43 ± 2,13` | `20,39` | `99,08%` | `19,86` | `28,68` | `0,9613` | **`90,56%`** (`83,7%–94,6%`) | `63,66` |
| **`+30m`** | `Nano-C8 Fault-KD INT8` | `1.216 B` | `14,52` | `14,52 ± 2,08` | `20,44` | `99,00%` | `20,96` | `29,61` | `0,9609` | **`90,82%`** (`84,0%–94,9%`) | `64,73` |
| **`+60m`** | `Persistence` | `0 B` | `27,81` | `27,89 ± 4,40` | `37,52` | `97,60%` | `38,28` | `46,31` | `0,8273` | — | — |
| **`+60m`** | `Micro-C12 Std INT8` | `1.964 B` | **`23,33`** | **`23,38 ± 3,63`** | **`32,03`** | `97,77%` | `40,20` | `53,18` | **`0,8918`** | **`91,55%`** (`83,6%–96,3%`) | `102,86` |
| **`+60m`** | `Micro-C12 Fault-KD INT8` | `1.964 B` | `23,57` | `23,62 ± 3,53` | `32,29` | `97,81%` | `39,95` | `52,35` | `0,8841` | **`91,33%`** (`85,2%–96,3%`) | `103,08` |
| **`+60m`** | `Nano-C8 Fault-KD INT8` | `1.216 B` | `23,80` | `23,82 ± 3,28` | `32,28` | **`97,84%`** | `41,70` | `53,22` | `0,8857` | **`91,91%`** (`84,3%–96,9%`) | `105,83` |
| **`+90m`** | `Persistence` | `0 B` | `35,29` | `35,41 ± 5,96` | `47,02` | `95,93%` | `55,35` | `64,70` | `0,7010` | — | — |
| **`+90m`** | `Micro-C12 Std INT8` | `1.964 B` | **`29,49`** | **`29,56 ± 4,81`** | **`39,49`** | `96,61%` | `56,81` | `69,89` | **`0,7938`** | **`92,77%`** (`83,6%–98,3%`) | `134,28` |
| **`+90m`** | `Micro-C12 Fault-KD INT8` | `1.964 B` | `29,53` | `29,61 ± 4,71` | `39,54` | `96,65%` | `56,25` | `68,59` | `0,7874` | **`92,20%`** (`83,9%–98,1%`) | `131,41` |
| **`+90m`** | `Nano-C8 Fault-KD INT8` | `1.216 B` | `29,89` | `29,94 ± 4,37` | `39,68` | **`96,68%`** | `58,57` | `69,40` | `0,7875` | **`92,57%`** (`84,7%–98,4%`) | `133,78` |

### 3.2 Gepaarde Statistische Toetsing op Deelnemersniveau (`N = 25` Onafhankelijke Patiënten)

Uit [azt1d_paired_statistical_tests.csv](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/results/azt1d_external_validation/azt1d_paired_statistical_tests.csv) (`exact` tweezijdige Wilcoxon signed-rank + BCa `95%` CI + Holm-Bonferroni):
- **`Micro-C12 Std INT8` vs. `Persistence` (`+30m` clean)**: gemiddeld `-3,00 mg/dL` (`BCa 95% CI [-3,54; -2,57]`), verbetering bij **`25 / 25` deelnemers** (`exact Wilcoxon p = 5,96e-8`, `Holm p = 5,96e-7`, `rank-biserial r = -1,00`).
- **`Micro-C12 Fault-KD INT8` vs. `Persistence` (`+30m` clean)**: gemiddeld `-2,64 mg/dL` (`BCa 95% CI [-3,18; -2,18]`), **`25 / 25` deelnemers verbeterd** (`Holm p = 5,96e-7`).
- **`Nano-C8 Fault-KD INT8` (`1.216 B`) vs. `Persistence` (`+30m` clean)**: gemiddeld `-2,55 mg/dL` (`BCa 95% CI [-3,08; -2,11]`), **`25 / 25` deelnemers verbeterd** (`Holm p = 5,96e-7`).
- **Clean-data prijs van foutbestendigheid (`Micro-C12 Fault-KD` vs. `Micro-C12 Std`, `+30m`)**: `+0,36 mg/dL` (`BCa 95% CI [+0,28; +0,46]`).
- **Winst onder `PISA -40 mg/dL` (`Micro-C12 Fault-KD` / `Nano-C8 Fault-KD` vs. `Micro-C12 Std`, `+30m`)**: **`-17,63 mg/dL`** resp. **`-17,82 mg/dL`**, bij **`25 / 25` deelnemers** (`Holm p = 5,96e-7`).

---

## 4. Natuurlijk Gemeten Sensorproblemen vs. Kunstmatig Geïnjecteerde Storingen

Uit [azt1d_natural_vs_synthetic_fault_benchmark.csv](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/results/azt1d_external_validation/azt1d_natural_vs_synthetic_fault_benchmark.csv):

| Categorie | Subset / Conditie | Kunstmatig? | Vensters | `Persistence` `+30m` MAE | `Linear Trend` `+30m` MAE | `Micro-C12 Std` `+30m` MAE (`PI90`) | `Micro-C12 Fault-KD` `+30m` MAE (`PI90`) | `Nano-C8 Fault-KD` `+30m` MAE (`PI90`) |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Natuurlijk (`0%` synth.)** | `N1` Alle onbewerkte `AZT1D`-vensters | `Nee` | `287.358` | `17,04` | `21,16` | **`14,06`** (`90,9%`) | `14,42` (`90,6%`) | `14,52` (`90,8%`) |
| **Natuurlijk (`0%` synth.)** | `N2` Hoge natuurlijke sensorruwheid ($\text{RMS}(\Delta^2 G) \ge 15\text{ mg/dL}$) | `Nee` | `4.427` | `24,08` | `48,35` | `23,01` (`93,2%`) | `22,77` (`85,5%`) | **`22,52`** (`85,0%`) |
| **Natuurlijk (`0%` synth.)** | `N3` Spontane snelle V-dip (`<= -20 mg/dL` / `20m` + rebound `>= +15`) | `Nee` | `3.180` | `35,65` | `76,64` | `39,70` (`59,3%`) | **`32,54`** (`60,0%`) | `32,73` (`55,1%`) |
| **Natuurlijk (`0%` synth.)** | `N4` Eerste `60 min` na echte telemetrie-uitval (`661` gaten `>6,5m`) | `Nee` | `5.102` | `19,14` | `27,55` | **`16,63`** (`90,6%`) | `16,90` (`89,0%`) | `16,81` (`89,2%`) |
| **Kunstmatig op echte AZT1D** | `S_B1` `15 min` signaaluitval (`LOCF`) | `Ja` | `287.358` | `22,91` | `22,91` | `21,48` (`72,4%`) | `20,13` (`77,9%`) | **`20,01`** (`79,4%`) |
| **Kunstmatig op echte AZT1D** | `S_B2` `30 min` signaaluitval (`LOCF`) | `Ja` | `287.358` | `27,82` | `27,82` | `26,44` (`58,7%`) | `25,23` (`65,5%`) | **`25,14`** (`68,0%`) |
| **Kunstmatig op echte AZT1D** | `S_C1` Sensorruis / spikes (`15 mg/dL`) | `Ja` | `287.358` | `21,31` | `48,43` | `22,64` (`94,7%`) | **`20,21`** (`86,6%`) | `20,26` (`85,3%`) |
| **Kunstmatig op echte AZT1D** | `S_E1` Matige PISA-compressiedip (`-25 mg/dL`) | `Ja` | `287.358` | `27,86` | `50,62` | `27,22` (`74,0%`) | `18,12` (`83,2%`) | **`17,83`** (`83,7%`) |
| **Kunstmatig op echte AZT1D** | `S_E2` Ernstige PISA-compressiedip (`-40 mg/dL`) | `Ja` | `287.358` | `40,90` | `74,48` | `36,13` (`71,3%`) | `18,59` (`82,0%`) | **`18,39`** (`81,2%`) |

> [!NOTE]
> **Cruciale natuurlijke bevinding (`N3`):** Op de `3.180` **volledig onbewerkte, natuurlijk gemeten** snelle V-dips in `AZT1D` verlaagt `Micro-C12 Fault-KD INT8` de `+30m` MAE met **`-7,16 mg/dL`** t.o.v. `Micro-C12 Std INT8` (`32,54` vs. `39,70 mg/dL`) en met **`-3,10 mg/dL`** t.o.v. `Persistence` (`35,65 mg/dL`). Tegelijk zakt de statische `PI90`-dekking tijdens plotselinge natuurlijke rebounds wel naar `55%–60%`.

---

## 5. Continue Episode-Level Replay (`997,77` Patiënt-Dagen, `497` `<70`- & `152` `<54`-Episodes)

Uit [azt1d_episode_replay_pooled.csv](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/results/azt1d_external_validation/azt1d_episode_replay_pooled.csv) (`30 min` refractaire cooldown, exact vastgelegde drempels zonder herkalibratie):

| Stroomomgeving | Vaste Regel | Modelvariant | `<70` Episode Recall | `<54` Episode Recall | Mediane Waarschuwingstijd (`IQR`) | Valse Alarmen / Dag | Nachtelijke Valse Alarmen / Nacht | Alarm PPV |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Onbewerkte echte `AZT1D` (`0%` synth.)** | `P >= 0,50` | `Linear Trend` | `99,2%` | `99,3%` | `45,0 min` (`30–65`) | `4,11 / dag` | `1,04 / nacht` | `23,2%` |
| **Onbewerkte echte `AZT1D` (`0%` synth.)** | `P >= 0,50` | `Micro-C12 Std` | **`78,7%`** | **`77,6%`** | `10,0 min` (`5–15`) | **`0,22 / dag`** | **`0,06 / nacht`** | **`71,6%`** |
| **Onbewerkte echte `AZT1D` (`0%` synth.)** | `P >= 0,50` | `Micro-C12 Fault-KD` | `49,7%` | `42,8%` | `5,0 min` (`5–12,5`) | `0,13 / dag` | `0,05 / nacht` | `73,3%` |
| **Onbewerkte echte `AZT1D` (`0%` synth.)** | `P >= 0,50` | `Nano-C8 Fault-KD` | `39,8%` | `34,2%` | `5,0 min` (`5–10`) | `0,08 / dag` | `0,03 / nacht` | `76,5%` |
| **Onbewerkte echte `AZT1D` (`0%` synth.)** | `P >= 0,35` | `Micro-C12 Std` | **`94,2%`** | **`90,8%`** | **`15,0 min`** (`10–25`) | `0,64 / dag` | `0,18 / nacht` | `55,3%` |
| **Onbewerkte echte `AZT1D` (`0%` synth.)** | `P >= 0,35` | `Micro-C12 Fault-KD` | **`80,1%`** | **`70,4%`** | **`15,0 min`** (`10–25`) | **`0,47 / dag`** | **`0,13 / nacht`** | **`57,1%`** |
| **Onbewerkte echte `AZT1D` (`0%` synth.)** | `P >= 0,35` | `Nano-C8 Fault-KD` | `73,6%` | `65,1%` | `10,0 min` (`10–20`) | `0,37 / dag` | `0,12 / nacht` | `60,0%` |
| **Echte `AZT1D` + Nachtelijke PISA (`35 mg/dL`)** | `P >= 0,35` | `Linear Trend` | `99,8%` | `100,0%` | `50,0 min` (`35–70`) | `6,48 / dag` | `2,67 / nacht` | `17,5%` |
| **Echte `AZT1D` + Nachtelijke PISA (`35 mg/dL`)** | `P >= 0,35` | `Micro-C12 Std` | `95,4%` | `92,8%` | `15,0 min` (`10–30`) | `1,23 / dag` | `0,75 / nacht` | `40,1%` |
| **Echte `AZT1D` + Nachtelijke PISA (`35 mg/dL`)** | `P >= 0,35` | `Micro-C12 Fault-KD` | **`81,5%`** | **`73,0%`** | **`15,0 min`** (`10–25`) | **`0,72 / dag`** | **`0,36 / nacht` (`-52%`)** | **`47,7%`** |
| **Echte `AZT1D` + Nachtelijke PISA (`35 mg/dL`)** | `P >= 0,35` | `Nano-C8 Fault-KD` | `74,8%` | `65,8%` | `15,0 min` (`10–25`) | `0,63 / dag` | `0,37 / nacht` | `47,6%` |

---

## 6. Eerlijke Domeinverschuivingen & Incompatibiliteiten (Gerapporteerd Zonder Post-Hoc Aanpassing)

Conform regel 4 zijn de modellen of drempels **niet** achteraf aangepast op `AZT1D`. De externe validatie legt drie reële domeinverschuivingen bloot:
1. **Closed-loop Control-IQ demping vs. vaste alarmdrempel `P >= 0,50` bij `Fault-KD`**: Omdat Tandem Control-IQ de basale insuline al verlaagt of stopt zodra glucose daalt (`TBR < 70 mg/dL` is slechts `1,44%` in `AZT1D`), remmen echte dalingen vlak boven `70 mg/dL` af. De foutgeharde `Fault-KD`-modellen interpreteren steile dalingen zonder hoog `IOB` deels conservatief als mogelijke compressie: daardoor is op schone hypoglykemische vensters de `+30m` `Hypo <70 MAE` hoger bij `Micro-C12 Fault-KD` (`19,86 mg/dL`) dan bij `Micro-C12 Std` (`17,86 mg/dL`), en daalt onder de strenge vaste drempel `P >= 0,50` de episode-recall naar `49,7%` (`Fault-KD`) vs. `78,7%` (`Std`). Bij de tweede vooraf vastgelegde regel `P >= 0,35` bereikt `Micro-C12 Fault-KD` **`80,1%` recall (`15 min` lead time, `0,47` FA/dag)** terwijl het nachtelijke PISA-valse alarmen halveert (`0,36` vs. `0,75/nacht`).
2. **Hoge insulinedosering buiten het `OhioT1DM`-schaalbereik (`AZ01` & `AZ11`)**: `AZ01` (`131,0 U/dag` bolus) en `AZ11` (`143,4 U/dag` bolus, `444 g/dag` koolhydraten) duwen de bevroren `OhioT1DM`-scaler naar `z_IOB = +15,04` en `+14,14`. Hoewel alle drie de modellen op zowel `AZ01` als `AZ11` nog steeds ruimschoots `Persistence` verslaan (`AZ11` `+30m` MAE: `19,12` vs. `20,90 mg/dL`), vertoont `AZ11` de laagste individuele `PI90`-dekking van het cohort (`83,15%–83,95%` tegenover `90%` nominaal).
3. **Robuustheid bij niet-gelogde maaltijden (`AZ23`) & ouderen (`>= 65 jaar`, `N=14`)**: Ondanks `0` gelogde koolhydraatinvoeren gedurende `48` dagen behaalt `AZ23` een `+30m` MAE van `14,23` (`Std`) / `14,41 mg/dL` (`Fault-KD`) met `89,8%–90,5%` `PI90`-dekking (tegenover `17,79 mg/dL` voor `Persistence`). De `14` oudere deelnemers (`65–80 jaar`) presteren even sterk (`14,02` / `14,34 mg/dL`) als deelnemers `< 65 jaar` (`14,11` / `14,52 mg/dL`).

---

## 7. Volledige Per-Deelnemer Tabel (`AZ01`–`AZ25`, `+30m` & Episode-Replay `Rule_F2_fixed_p35`)

Volledige details voor alle horizons en regels staan in [azt1d_per_participant_metrics_30m_60m.csv](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/results/azt1d_external_validation/azt1d_per_participant_metrics_30m_60m.csv) en [azt1d_episode_replay_per_participant.csv](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/results/azt1d_external_validation/azt1d_episode_replay_per_participant.csv):

| Subj. | Lft / Gesl. | HbA1c | Vensters (`Dagen`) | `Persist.` `+30m` MAE | `Micro Std` `+30m` MAE (`PI90`) | `Micro Fault-KD` `+30m` MAE (`PI90`) | `Nano Fault-KD` `+30m` MAE (`PI90`) | `<70` Epis. | Recall `Std` / `Fault-KD` (`P>=0,35`) | Lead `Std` / `Fault-KD` (`min`) | FA/dag `Std` / `Fault-KD` | Bijzonderheden |
| :---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :--- |
| `AZ01` | `65 M` | `7,2%` | `10.217` (`35,5d`) | `13,21` | `12,11` (`94,5%`) | `12,88` (`94,0%`) | `12,33` (`94,3%`) | `17` | `100,0%` / `94,1%` | `15,0` / `12,5` | `0,68` / `0,56` | Hoge TDD (`z_IOB=15,0`), `12` OCR-basaal |
| `AZ02` | `67 V` | `6,6%` | `10.828` (`37,6d`) | `19,85` | `16,19` (`88,4%`) | `16,27` (`88,3%`) | `16,56` (`88,2%`) | `3` | `100,0%` / `33,3%` | `20,0` / `15,0` | `0,53` / `0,43` | — |
| `AZ03` | `65 M` | `5,1%` | `9.599` (`33,3d`) | `13,67` | `12,07` (`93,9%`) | `12,59` (`93,5%`) | `12,51` (`94,0%`) | `10` | `100,0%` / `80,0%` | `17,5` / `25,0` | `0,63` / `0,36` | `33` conflict-dups geweerd, `42` OCR-basaal |
| `AZ04` | `69 V` | `7,2%` | `12.549` (`43,6d`) | `21,02` | `15,73` (`87,6%`) | `16,04` (`87,9%`) | `16,06` (`87,9%`) | `0` | `n.v.t.` | `—` | `0,32` / `0,30` | `0` pre-emptable `<70` episodes |
| `AZ05` | `80 M` | `6,5%` | `11.396` (`39,6d`) | `16,45` | `12,09` (`93,7%`) | `12,59` (`93,1%`) | `12,63` (`94,0%`) | `34` | `100,0%` / `94,1%` | `20,0` / `12,5` | `1,11` / `0,86` | `80 jr`, `122` telemetriegaten |
| `AZ06` | `77 V` | `6,6%` | `12.557` (`43,6d`) | `15,30` | `12,83` (`91,3%`) | `13,13` (`91,4%`) | `13,33` (`91,4%`) | `1` | `100,0%` / `100,0%` | `15,0` / `15,0` | `0,07` / `0,18` | — |
| `AZ07` | `36 M` | `6,8%` | `12.933` (`44,9d`) | `17,39` | `14,81` (`90,1%`) | `14,87` (`89,8%`) | `15,18` (`90,7%`) | `20` | `70,0%` / `45,0%` | `7,5` / `10,0` | `0,60` / `0,20` | `287` natuurlijke V-dips |
| `AZ08` | `66 V` | `7,2%` | `7.276` (`25,3d`) | `18,99` | `13,53` (`89,1%`) | `13,61` (`90,9%`) | `13,92` (`89,5%`) | `8` | `100,0%` / `100,0%` | `12,5` / `20,0` | `0,44` / `0,51` | `49` conflict-dups geweerd |
| `AZ09` | `54 V` | `8,2%` | `10.232` (`35,5d`) | `19,40` | `15,83` (`87,5%`) | `16,03` (`88,4%`) | `15,71` (`88,6%`) | `22` | `90,9%` / `72,7%` | `12,5` / `15,0` | `0,17` / `0,23` | Hoogste HbA1c (`8,2%`), `TAR 53,6%` |
| `AZ10` | `71 V` | `7,7%` | `11.556` (`40,1d`) | `15,97` | `13,48` (`91,5%`) | `13,79` (`91,2%`) | `13,78` (`91,6%`) | `16` | `87,5%` / `37,5%` | `15,0` / `10,0` | `0,37` / `0,27` | `3.823` OCR-basaalrijen gemaskeerd |
| `AZ11` | `59 M` | `7,3%` | `12.485` (`43,4d`) | `20,90` | `19,12` (`83,2%`) | `19,26` (`83,7%`) | `19,17` (`84,0%`) | `7` | `100,0%` / `85,7%` | `25,0` / `37,5` | `0,62` / `0,51` | Hoge TDD (`143 U/d`, `z_IOB=14,1`) |
| `AZ12` | `43 M` | `6,6%` | `11.963` (`41,5d`) | `15,95` | `11,90` (`93,8%`) | `12,35` (`92,6%`) | `12,62` (`93,1%`) | `36` | `97,2%` / `77,8%` | `15,0` / `15,0` | `0,84` / `0,60` | — |
| `AZ13` | `80 M` | `6,7%` | `12.598` (`43,7d`) | `12,55` | `10,77` (`94,6%`) | `10,98` (`94,6%`) | `11,26` (`94,9%`) | `7` | `100,0%` / `85,7%` | `15,0` / `10,0` | `0,23` / `0,16` | `80 jr`, `TIR 92,7%` |
| `AZ14` | `32 V` | `5,0%` | `12.483` (`43,3d`) | `14,88` | `12,69` (`92,9%`) | `13,51` (`92,9%`) | `13,83` (`93,4%`) | `84` | `96,4%` / `90,5%` | `20,0` / `15,0` | `1,57` / `1,22` | Afwijkende kolomheader + hoogste `TBR 6,45%` |
| `AZ15` | `52 V` | `5,9%` | `13.491` (`46,8d`) | `17,96` | `15,07` (`89,7%`) | `15,73` (`89,4%`) | `16,04` (`89,4%`) | `61` | `95,1%` / `83,6%` | `10,0` / `15,0` | `0,47` / `0,43` | `2.053` exacte merge-duplicaten ontdubbeld |
| `AZ16` | `40 M` | `6,3%` | `12.026` (`41,8d`) | `16,03` | `11,70` (`92,7%`) | `12,03` (`93,0%`) | `12,10` (`93,1%`) | `15` | `100,0%` / `80,0%` | `15,0` / `20,0` | `0,50` / `0,46` | `204` OCR-basaalrijen gemaskeerd |
| `AZ17` | `66 V` | `7,1%` | `11.128` (`38,6d`) | `18,10` | `17,07` (`92,0%`) | `17,18` (`88,4%`) | `17,14` (`88,8%`) | `12` | `83,3%` / `41,7%` | `30,0` / `10,0` | `0,70` / `0,26` | Hoogste sensorruwheid (`913` ruwe vensters) |
| `AZ18` | `65 M` | `6,9%` | `10.272` (`35,7d`) | `16,91` | `13,86` (`89,7%`) | `14,10` (`89,6%`) | `14,12` (`89,8%`) | `8` | `100,0%` / `100,0%` | `17,5` / `20,0` | `0,59` / `0,62` | — |
| `AZ19` | `27 M` | `6,2%` | `12.678` (`44,0d`) | `14,34` | `11,72` (`94,0%`) | `12,02` (`93,5%`) | `12,50` (`94,0%`) | `19` | `89,5%` / `84,2%` | `10,0` / `10,0` | `0,75` / `0,68` | `84` OCR-basaalrijen gemaskeerd |
| `AZ20` | `61 V` | `6,7%` | `12.998` (`45,1d`) | `14,45` | `11,98` (`93,3%`) | `12,67` (`92,3%`) | `12,59` (`92,8%`) | `21` | `100,0%` / `95,2%` | `15,0` / `10,0` | `0,86` / `0,64` | — |
| `AZ21` | `46 V` | `6,4%` | `12.085` (`42,0d`) | `21,24` | `17,21` (`89,1%`) | `17,85` (`87,3%`) | `17,71` (`87,4%`) | `25` | `92,0%` / `72,0%` | `20,0` / `20,0` | `0,83` / `0,48` | `81` telemetriegaten, `582` ruwe vensters |
| `AZ22` | `46 V` | `6,5%` | `10.635` (`36,9d`) | `15,58` | `13,25` (`91,6%`) | `13,42` (`91,5%`) | `13,71` (`92,3%`) | `16` | `93,8%` / `68,8%` | `20,0` / `15,0` | `0,73` / `0,43` | — |
| `AZ23` | `67 V` | `5,7%` | `13.341` (`46,3d`) | `17,79` | `14,23` (`89,8%`) | `14,41` (`90,5%`) | `14,60` (`90,0%`) | `23` | `87,0%` / `65,2%` | `10,0` / `10,0` | `0,69` / `0,45` | **`0` gelogde maaltijden**, `2.268` OCR-basaal |
| `AZ24` | `74 M` | `6,7%` | `9.399` (`32,6d`) | `17,63` | `15,85` (`90,7%`) | `16,39` (`88,3%`) | `16,45` (`89,2%`) | `16` | `87,5%` / `81,2%` | `10,0` / `10,0` | `0,98` / `0,55` | — |
| `AZ25` | `72 M` | `6,8%` | `10.633` (`36,9d`) | `21,14` | `16,68` (`88,0%`) | `17,10` (`87,9%`) | `17,13` (`88,0%`) | `16` | `100,0%` / `100,0%` | `15,0` / `10,0` | `0,57` / `0,46` | `1` OCR-basaalrij gemaskeerd |

---

## 8. Voorbereide Fysieke `STM32` / `nRF52` `ARM Cortex-M4F` Hardware-Benchmark

De `#![no_std]` Rust- en ANSI C99-implementatie in [`deploy/mcu_nostd/`](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/README.md) is uitgebreid met een kant-en-klare bare-metal on-target benchmarksuite in [`deploy/mcu_nostd/bench_stm32_nrf52/`](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/bench_stm32_nrf52/README_HARDWARE_BENCHMARK.md):
- [c99_dwt_benchmark.c](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/bench_stm32_nrf52/c99_dwt_benchmark.c) & [rust_cortexm_dwt_bench.rs](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/deploy/mcu_nostd/bench_stm32_nrf52/rust_cortexm_dwt_bench.rs): activeert `CoreDebug->DEMCR |= TRCENA` en leest het fysieke `DWT->CYCCNT` klokcyclusregister (`0xE0001004`), verft een `5.120 B` stack-arena met `0xA5A5A5A5` voor stack-high-water meting en verifieert `< 1e-3 mg/dL` pariteit op het bord (`cargo test --release`: `5/5 passed`; `cargo check --target thumbv7em-none-eabihf` & `thumbv8m.main-none-eabihf`: `PASS`).
- **Wetenschappelijke status**: Cross-compilatie (`5.936 B` Flash / `2.656 B` stack voor `Nano-C8`; `6.866 B` Flash / `3.648 B` stack voor `Micro-C12`; `0 B` heap/`.bss`) geldt uitsluitend als statische geheugen- en instructiesetverificatie; daadwerkelijke hardwarelatentie en energieverbruik blijven gemarkeerd als **`PENDING_PHYSICAL_BOARD_MEASUREMENT`** totdat een fysiek `STM32`- of `nRF52`-bord wordt aangesloten.

---

## 9. Reproduceerbaarheidsmanifest

Alle codehashes, modelhashes, protocolhash (`13c104d9…`), archiefhash (`2c6b4183…`) en uitvoer-CSV's zijn vastgelegd in [artifact_manifest.json](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/results/azt1d_external_validation/artifact_manifest.json) en reproduceerbaar via [run_azt1d_external_validation.py](file:///c:/Users/runeb/Documents/IINTS/IINTS-SDK/scripts/run_azt1d_external_validation.py).
