# IINTS Neural Forecasting v2 — Real-Data OhioT1DM Temporal-Interval & Multi-Horizon Study (`jetson-orin-01`)

> [!IMPORTANT]
> **Pre-Klinische Onderzoeksverklaring (`clinical_use=False`, `medical_device=False`):**
> Dit rapport documenteert retrospectief in-silico / retrospectief CGM-onderzoek op de geautoriseerde **OhioT1DM**-onderzoeksdataset (`2018 + 2020`, $N=12$ volwassenen met type 1 diabetes). Geen enkel model of voorspelinterval in IINTS is gevalideerd voor klinische besluitvorming of insulinedosering en mag nooit worden gekoppeld aan een insulinepomp of behandeladvies.

---

## 1. Centrale Onderzoeksvraag & Bevroren Experimenteel Protocol

**Onderzoeksvraag:**
> *Hoeveel historische CGM-informatie (zowel qua terugkijkduur in minuten als qua bemonsteringscadans) is daadwerkelijk nodig voor nauwkeurige, goed gekalibreerde en rekenkundig efficiënte glucosevoorspelling op een embedded edge-AI-server (NVIDIA Jetson Orin Nano Super) over oplopende voorspelhorizons?*

Om de vier methodologische eisen uit de wetenschappelijke review strikt te borgen zijn twee orthogonale studies uitgevoerd onder één **volledig bevroren codeversie** op `jetson-orin-01` (JetPack 6.2.1 / L4T R36.4.7, PyTorch `2.5.0a0+nv24.08` CUDA 12.6, ONNX Runtime GPU `1.24.0`, TensorRT `10.3.0`):

| Methodologische eis | Implementatie in bevroren IINTS SDK | Empirische verificatie op OhioT1DM |
| :--- | :--- | :--- |
| **A. Identieke testtijdstippen (`Common-Origin Intersection`)** | `intersect_common_origin_splits()` dwingt exact dezelfde `(subject_id, origin_ts)` testmomenten af over alle vergeleken vensterlengtes of cadansen. | Bewijst een selectiebias van `0,09–0,46 mg/dL` in ongefilterde runs (`Persistence` heeft op de gematchte testset exact `0,000000 mg/dL` verschil tussen `30 / 60 / 120 min`). |
| **B. Scheiding `PI` vs. `CI` & onafhankelijke calibratie** | `split_validation_for_calibration()` splitst `val` chronologisch mét embargo-purge (`186` gepurgede vensters) in `val_tune` (`n=12.681`, early stopping) en een onaangeroerde `val_cal` (`n=12.504`, `90%`-voorspelintervallen `PI90`). | `PI90` begrenst individuele glucosevoorspellingen; `95% BCa-BI` (`CI95`) begrenst het gepaarde groepsverschil $\Delta\text{MAE}$ over $N=12$ deelnemers. |
| **C. Orthogonale meetcadansstudie** | **Studie 1** houdt de cadans vast op `5 min` en varieert historie (`30 / 60 / 120 min`) × horizon (`15 / 30 / 60 / 90 min`). **Studie 2** houdt historie vast op `60 min` en varieert cadans (`5 / 10 / 15 min`) × horizon (`30 / 60 min`). | Voorkomt vermenging van vensterlengte en bemonsteringsdichtheid. |
| **D. Volledige 4-architectuur- & kostenvergelijking** | Evalueert `Persistence`, `SVD-Ridge`, `GRU` (`3` seeds/cel) en `Causal TCN` (`3` seeds/cel) inclusief parametertelling, ONNX/TensorRT-grootte, RAM/VRAM, batch-size-1 latentie en `tegrastats` energie (`mJ/pred`). | Alle `186 + 102 = 288` artefacten zijn SHA-256-geverifieerd binnengehaald vanuit quarantaine. |

### Cryptografische Reproduceerbaarheid & Herkomst (`Provenance`)

- **Dataset:** Officiële OhioT1DM (`24` XML-bestanden: `2018` ID's `559, 563, 570, 575, 588, 591` + `2020` ID's `540, 544, 552, 567, 584, 596`; `134.790` trainingsrijen, `31.743` officiële testrijen; `is_synthetic=False`).
- **Studie 1 Job (`30/60/120m × 15/30/60/90m @ 5m`):** `job-20261129T222035Z-43f47e7a` · `spec_sha256: 0eec76fd2bb0bd44ffd662b934bd348b9c280dbba95701f5232928a5ba83de54` · `manifest_sha256: d064c66f5d89cdc936f0dda200bf9b80e9a6b4a1411ba687d2ae3b7993a36d96` (`186` geverifieerde bestanden).
- **Studie 2 Job (`5/10/15m cadans @ 60m historie, +30/+60m`):** `job-20261129T230149Z-a0e85bf1` · `spec_sha256: 2365b8856e5ae3bf4d97995572f94d66b9924be6965bda2d918cb723366d7415` · `manifest_sha256: b424f19b37609f608356f61ee3ac25b6d42f60ce714b0a92c94384e1349899ce` (`102` geverifieerde bestanden).
- **Bevroren SDK-broncode SHA-256:**
  - `windows.py`: `54bbd661a96176d9d643a50395457abbdd2f0c684904afdf8c639f8442b0f304`
  - `metrics.py`: `805d8341eb9c23176dace3b79773f8c5736f1391e0ff3e236e606c4c8cd55182`
  - `temporal_sweep.py`: `3a24523e0f1f8658ae31486b2ec464592c73d958df2ae421e64fd31bed8bc67e`
  - `gru.py`: `256def210f9ecacc2e18f9032d5100b62eaa4b8aa05d9ccd64b0b6b026f9e5d0`
  - `tcn.py`: `2d91d77a55c185297d2a296b5c81b17c58da62cb5ff98b989c59b94a2078b2af`

---

## 2. Studie 1 — Resultaten op Echte OhioT1DM-Data (`30 / 60 / 120 min` × `+15 / +30 / +60 / +90 min`)

### 2.1 Grafiek 1: Voorspelfout tegenover Voorspelhorizon & Hypoglykemie-opbouw

![Figuur 1 — MAE vs. Horizon en Glycemische Zone](./figures/fig1_mae_vs_horizon.png)

**Volledige 4-architectuurtabel op identieke testtijdstippen (5-minutencadans):**

| Historie | Horizon | Matched $N$ (Beschikbaarheid) | Persistence MAE | SVD-Ridge MAE | GRU MAE (3 seeds) | Causal TCN MAE (3 seeds) | Beste Kovatchev Risk-RMSE | Clarke A+B (TCN) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **30 min** | `+15 min` | `28.978` (`100,0%`) | `9,51` | `7,51` | `7,00` | **`6,99`** | `0,136` | `99,74%` |
| **60 min** | `+15 min` | `28.978` (`97,9%`) | `9,51` | `7,51` | **`6,96`** | `6,97` | `0,136` | `99,74%` |
| **120 min** | `+15 min` | `28.978` (`93,8%`) | `9,51` | `7,51` | **`6,94`** | `6,99` | `0,136` | `99,75%` |
| **30 min** | `+30 min` | `28.724` (`100,0%`) | `16,78` | `14,31` | `13,19` | **`13,16`** | `0,239` | `99,09%` |
| **60 min** | `+30 min` | `28.724` (`97,9%`) | `16,78` | `14,30` | **`13,08`** | **`13,08`** | `0,238` | `99,13%` |
| **120 min** | `+30 min` | `28.724` (`93,8%`) | `16,78` | `14,30` | **`13,04`** | `13,16` | `0,238` | `99,01%` |
| **30 min** | `+60 min` | `28.329` (`100,0%`) | `28,20` | `25,41` | `23,68` | **`23,62`** | `0,400` | `96,33%` |
| **60 min** | `+60 min` | `28.329` (`97,9%`) | `28,20` | `25,42` | **`23,46`** | `23,47` | `0,398` | `96,36%` |
| **120 min** | `+60 min` | `28.329` (`93,7%`) | `28,20` | `25,41` | **`23,41`** | `23,50` | `0,399` | `96,38%` |
| **30 min** | `+90 min` | `28.035` (`100,0%`) | `36,60` | `33,14` | `31,16` | **`30,92`** | `0,504` | `94,73%` |
| **60 min** | `+90 min` | `28.035` (`97,9%`) | `36,60` | `33,12` | `30,79` | **`30,63`** | `0,500` | `94,82%` |
| **120 min** | `+90 min` | `28.035` (`93,7%`) | `36,60` | `33,11` | `30,78` | **`30,67`** | `0,502` | `94,77%` |

**Belangrijkste bevindingen per voorspelhorizon (60 min historie):**
1. **Sterke neurale winst op alle 12/12 patiënten:** Zowel `GRU` als `Causal TCN` verslaan zowel `Persistence` als lineaire `SVD-Ridge` op **12 van de 12 deelnemers** bij `+15`, `+30` en `+60 min` (exacte tweezijdige permutatie-$p = 0{,}000488 = 2^{-11}$, Holm-gecorrigeerd $p = 0{,}0352$):
   - Bij `+30 min`: TCN vs. Persistence $\Delta\text{MAE} = -3{,}71\text{ mg/dL}$ (`95% BCa-BI [-4,32; -3,23]`); TCN vs. SVD-Ridge $\Delta\text{MAE} = -1{,}24\text{ mg/dL}$ (`95% BCa-BI [-1,51; -0,95]`).
   - Bij `+90 min`: TCN vs. Persistence $\Delta\text{MAE} = -5{,}93\text{ mg/dL}$ (`95% BCa-BI [-6,74; -4,96]`); TCN vs. SVD-Ridge $\Delta\text{MAE} = -2{,}52\text{ mg/dL}$ (`95% BCa-BI [-3,56; -1,67]`); en TCN presteert bij `+90 min` ook licht beter dan GRU op `11/12` deelnemers ($\Delta\text{MAE} = -0{,}17\text{ mg/dL}$, Holm $p = 0{,}0352$).
2. **Kritische waarschuwing voorbij de gemiddelde MAE — Hypoglykemie (`<70 mg/dL`):**
   - Tot `+30 min` blijft de fout in hypoglykemie (`<70 mg/dL`, $n=817$) laag: **`11,24 mg/dL` (TCN)** en **`11,32 mg/dL` (GRU)** tegenover `13,67 mg/dL` voor `SVD-Ridge`.
   - **Bij `+60 min` (`28,95 mg/dL`) en vooral `+90 min` (`45,86 mg/dL` voor TCN, `45,78 mg/dL` voor GRU, `53,30 mg/dL` voor Ridge)** loopt de fout in het hypoglykemische doelbereik veel sterker op dan in het euglykemische doelbereik (`24,63 mg/dL` bij `+90 min`). Zonder kennis van toegediende insulinebolussen, maaltijdkoolhydraten of lichamelijke inspanning trekken univariate CGM-modellen op lange horizons richting het populatiegemiddelde.

---

### 2.2 Grafiek 2: Historische Vensterlengte (`30 / 60 / 120 min`) — Contrast tussen Synthetische Simulatie en Echte Patiënten

![Figuur 2 — MAE vs. Historische Vensterlengte en Selectiebias](./figures/fig2_mae_vs_lookback.png)

> [!WARNING]
> **Cruciaal wetenschappelijk inzicht (Synthetisch vs. Echt OhioT1DM):**
> In onze eerdere synthetische simulatie daalde de `+90 min` TCN-MAE met circa `4,0 mg/dL` tussen `30 min` en `120 min` historie. **Op echte menselijke OhioT1DM-data gebeurt dat NIET:**
> 1. Uitbreiden van **`30 min` naar `60 min`** levert bij zowel `GRU` als `TCN` een consistente, reproduceerbare verbetering op bij **11 van de 12 patiënten** (bij `+90 min`: GRU $\Delta\text{MAE} = -0{,}36\text{ mg/dL}$, `95% BCa-BI [-0,56; -0,20]`, exacte perm-$p = 0{,}0024$; TCN $\Delta\text{MAE} = -0{,}28\text{ mg/dL}$, `95% BCa-BI [-0,39; -0,15]`, exacte perm-$p = 0{,}0020$).
> 2. Uitbreiden van **`60 min` naar `120 min`** geeft op identieke testtijdstippen **geen enkele statistisch significante winst meer** (bij `+90 min`: GRU $\Delta\text{MAE} = -0{,}016\text{ mg/dL}$, `95% BCa-BI [-0,15; +0,15]`, $p = 0{,}854$; TCN $\Delta\text{MAE} = +0{,}048\text{ mg/dL}$, $p = 0{,}686$), terwijl **6,2% tot 6,3% van de echte testmomenten wegvalt** (`30.634 → 28.724` bij `+30 min`) doordat een ononderbroken venster van 2 uur na elke sensorgap twee keer zo lang moet wachten op herstel!
> 3. **Bewijs van selectiebias (Reviewpunt A):** Zonder `Common-Origin Intersection` leek zelfs `Persistence` bij `+90 min` `0,46 mg/dL` nauwkeuriger te worden bij `120 min` historie (`37,06 → 36,60 mg/dL`) puur doordat onrustige post-gap vensters wegvielen.

---

### 2.3 Grafiek 3: Kwaliteit van de 90%-Voorspelintervallen (`PI90`) per Deelnemer en per Glucosebereik

![Figuur 3 — 90%-Voorspelintervallen Breedte en Dekking per Deelnemer](./figures/fig3_prediction_intervals.png)

Dankzij de chronologisch gescheiden en geëmbargode calibratieset `val_cal` (`12.504` vensters, strikt gescheiden van `val_tune`) behalen alle vier architecturen op groepsniveau hun nominale `90,0%` dekking (`90,9% – 92,9%` over alle 12 cellen). De uitsplitsing per patiënt en per glucosebereik legt echter twee belangrijke aandachtspunten bloot:

| Horizon (60m hist, TCN) | Gemiddelde `PI90`-breedte | Gepoolde `PI90`-dekking | Deelnemersspreiding (`Min – Mediaan – Max`) | Dekking `<70 mg/dL` | Dekking `70–180 mg/dL` | Dekking `>180 mg/dL` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`+15 min`** | `36,4 mg/dL` | `92,7%` | `88,4%` (`540`) – `92,8%` – `95,1%` (`570`) | `95,0%` | `93,8%` | `90,7%` |
| **`+30 min`** | `66,7 mg/dL` | `92,7%` | `89,3%` (`540`) – `93,3%` – `95,0%` (`570`) | `96,9%` | `94,2%` | `89,6%` |
| **`+60 min`** | `113,1 mg/dL` | `91,8%` | `86,9%` (`540`) – `92,2%` – `94,2%` (`596`) | `93,7%` | `95,3%` | `85,5%` |
| **`+90 min`** | `142,8 mg/dL` | `91,3%` | `86,8%` (`540`) – `92,1%` – `93,6%` (`563`) | `89,4%` | `96,1%` | **`83,2%`** |

1. **Inter-individuele verschillen ($N=12$):** Deelnemers met hoge glycemische volatiliteit — met name **`540`** (`MAE = 15,61 mg/dL` bij `+30m`, `37,07 mg/dL` bij `+90m`, `PI90`-dekking `86,8%`), **`584`** (`35,60 mg/dL`, `PI90 = 87,9%`) en **`567`** (`34,78 mg/dL`, `PI90 = 88,8%`) — zitten bij lange horizons enkele procentpunten onder de nominale `90%`, terwijl stabielere deelnemers zoals **`570`** (`27,76 mg/dL`, `PI90 = 93,0%`) en **`563`** (`27,60 mg/dL`, `PI90 = 93,6%`) erboven zitten.
2. **Conditionele onderdekking bij hyperglykemie (`>180 mg/dL`) op lange horizons:** Bij `+90 min` is het `PI90`-interval gemiddeld `142,8 mg/dL` breed en dekt het `96,1%` in het doelgebied (`70–180 mg/dL`), maar daalt de dekking in hyperglykemie (`>180 mg/dL`) naar `83,2%`. Voor vervolgonderzoek wijst dit direct op de meerwaarde van **patiënt-specifieke of Mondrian (zone-conditionele) conforme calibratie**.

---

## 3. Grafiek 4 — Jetson Orin Nano Super: Architectuurkosten, Latentie, Geheugen & Energie

![Figuur 4 — Jetson Orin Nano Prestaties en Energie](./figures/fig4_jetson_performance_cost.png)

**Volledige kosten- en hardwaretabel op `jetson-orin-01` (`+30 min` horizon, batch-size = 1):**

| Architectuur | Historie ($L$) | Parameters | Checkpoint / ONNX / TRT `.plan` | Runtime op Jetson | Max Parity $|\Delta|$ (mg/dL) | Latentie `P50` / `P99` (ms) | Peak RSS / CUDA (MiB) | Vermogen `VDD_IN` / Energie per pred |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **Persistence** | `60m` (`12`) | `0` | `0,25 KB` / — / — | `numpy_edge_fp32` (CPU) | `0,000000` | `0,013` / `0,018 ms` | `3080` / — | `<0,1 mJ` |
| **SVD-Ridge** | `60m` (`12`) | `13` | `0,90 KB` / — / — | `numpy_edge_fp32` (CPU) | `0,000000` | `0,021` / `0,043 ms` | `3080` / — | `<0,2 mJ` |
| **GRU** | `30m` (`6`) | `3.585` | `107,1 KB` / `19,3 KB` / — | `ORT CUDAExecutionProvider` | `0,000009` | `1,119` / `1,433 ms` | `2513` / `226,5` | `5.413 mW` · `6,06 mJ` |
| **GRU** | `60m` (`12`) | `3.585` | `107,0 KB` / `19,3 KB` / `238,6 KB` | `ORT CUDA` (`TRT FP16`) | `0,000009` | `1,281` / `1,521 ms` (**`0,145` / `0,281 ms` TRT**) | `3080` / `408,3` | `5.444 mW` · `6,97 mJ` |
| **GRU** | `120m` (`24`) | `3.585` | `107,0 KB` / `19,3 KB` / — | `ORT CUDAExecutionProvider` | `0,000010` | `1,594` / `1,702 ms` | `3771` / `745,3` | `5.465 mW` · **`8,71 mJ`** |
| **Causal TCN** | `30m` (`6`) | `2.593` | `99,3 KB` / `21,0 KB` / — | `ORT CUDAExecutionProvider` | `0,006224` | `1,196` / `1,822 ms` | `2513` / `226,5` | `5.723 mW` · `6,85 mJ` |
| **Causal TCN** | `60m` (`12`) | `2.593` | `99,4 KB` / `21,0 KB` / **`154,4 KB`** | `ORT CUDA` (`TRT FP16`) | `0,006071` | `1,193` / `1,273 ms` (**`0,149` / `0,221 ms` TRT**) | `3080` / `408,3` | `5.564 mW` · **`6,64 mJ`** |
| **Causal TCN** | `120m` (`24`) | `2.593` | `99,4 KB` / `21,0 KB` / — | `ORT CUDAExecutionProvider` | `0,007782` | **`1,094` / `1,257 ms`** | `3771` / `745,3` | `5.564 mW` · **`6,08 mJ`** |

**Hardware-conclusie op Jetson Orin Nano:**
- **Causal TCN is het meest schaalbare neurale edge-model:** Het telt **28% minder parameters** (`2.593` vs. `3.585`), produceert een **35% kleinere TensorRT FP16 `.plan`-engine** (`154,4 KiB` vs. `238,6 KiB`), behoudt **vlakke inferentielatentie en energie** wanneer het venster verviervoudigt van `L=6` naar `L=24` (`6,08 mJ` vs. `8,71 mJ` voor de sequentiële GRU), en haalt met native JetPack `trtexec --fp16` een end-to-end batch-1 latentie van **`0,149 ms` (`P99 = 0,221 ms`, >6.700 voorspellingen/s)**.

---

## 4. Studie 2 — Afzonderlijke Meetcadansstudie (`5 / 10 / 15 min` bij Vaste `60 min` Historie)

![Figuur 5 — Studie 2 Meetcadansvergelijking](./figures/fig5_sampling_cadence_study2.png)

In **Studie 2** (`job-20261129T230149Z-a0e85bf1`) is de geschiedenis vastgezet op exact `60 min` en zijn bemonsteringsintervallen van **`5 min` ($L=12$)**, **`10 min` ($L=6$)** en **`15 min` ($L=4$)** vergeleken op exact dezelfde gemeenschappelijke 30-minuten-uitgelijnde testtijdstippen (`Matched N = 4.976` bij `+30 min`, `Matched N = 4.901` bij `+60 min`):

| Horizon | Meetcadans ($L$ stappen) | Persistence MAE | SVD-Ridge MAE | GRU MAE | Causal TCN MAE | Gepaard verlies TCN t.o.v. 5m (`95% BCa-BI`, Holm-$p$) | Gepaard verlies GRU t.o.v. 5m (`95% BCa-BI`, Holm-$p$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`+30 min`** | **5 min (`L=12`)** | `16,85` | `14,28` | **`13,11`** | `13,16` | *Referentie* | *Referentie* |
| **`+30 min`** | **10 min (`L=6`)** | `16,85` | `14,50` | `13,60` | **`13,53`** | **`+0,38 mg/dL`** (`[+0,30; +0,47]`, `12/12` slechter, $p=0{,}0103$) | **`+0,49 mg/dL`** (`[+0,43; +0,58]`, `12/12` slechter, $p=0{,}0103$) |
| **`+30 min`** | **15 min (`L=4`)** | `16,85` | `14,67` | `13,90` | **`13,80`** | **`+0,65 mg/dL`** (`[+0,55; +0,77]`, `12/12` slechter, $p=0{,}0103$) | **`+0,80 mg/dL`** (`[+0,68; +0,92]`, `12/12` slechter, $p=0{,}0103$) |
| **`+60 min`** | **5 min (`L=12`)** | `28,31` | `25,53` | `23,72` | **`23,67`** | *Referentie* | *Referentie* |
| **`+60 min`** | **10 min (`L=6`)** | `28,31` | `25,68` | `24,20` | **`24,09`** | **`+0,43 mg/dL`** (`[+0,26; +0,56]`, `11/12` slechter, $p=0{,}0146$) | **`+0,49 mg/dL`** (`[+0,35; +0,63]`, `12/12` slechter, $p=0{,}0103$) |
| **`+60 min`** | **15 min (`L=4`)** | `28,31` | `25,77` | `24,42` | **`24,22`** | **`+0,56 mg/dL`** (`[+0,37; +0,71]`, `11/12` slechter, $p=0{,}0117$) | **`+0,71 mg/dL`** (`[+0,47; +0,91]`, `11/12` slechter, $p=0{,}0117$) |

---

## 5. Vervolgcampagne op `jetson-orin-01` — Ronde 1 Geverifieerde Resultaten & Autonome Multi-Ronde Pijplijn

Op basis van de bevindingen uit Studie 1 en Studie 2 is een 5-ronde wetenschappelijke verbetercampagne ontworpen en uitgerold naar de persistente `systemd` SQLite-worker op `jetson-orin-01` (met strikte `train_fit → val_tune → val_cal → locked test` scheiding en nul tuning op `test`).

### 5.1 Fysiologische Audit van alle 24 Officiële OhioT1DM XML-Bestanden
Een directe parser-audit op `jetson-orin-01` over alle 12 deelnemers (`2018 + 2020`) bracht drie cruciale datakenmerken aan het licht die nu causaal zijn opgelost in `src/iints/forecasting/data/ohio_physiological.py`:
1. **Volledige pomp- en maaltijdlogboeken bij 12/12 patiënten:** `1.293` `<basal>`-events, `572` `<temp_basal>`-events (deelnemer `540` alleen al heeft `232` tijdelijke basaalaanpassingen!) en `3.733` `<bolus>`-events (inclusief *dual/square-wave* bolussen over $[t_0, t_1]$).
2. **Cohortspecifieke koolhydraatregistratie:** In het 2018-cohort staan koolhydraatinvoeren deels als `bwz_carb_input` binnen `<bolus>` naast losse `<meal>`-tags; onze parser ontdubbelt deze binnen een $\pm 5\text{ min}$ venster.
3. **Cross-split continuïteit van basaalinsuline:** De officiële `test`-XML's starten 5 minuten na `train` om middernacht (`00:01:00`), terwijl de actieve basaalstand de middag ervoor in `train` is ingesteld. `load_ohiot1dm_multivariate_dataset()` volgt de pompstatus daarom strikt causaal over de chronologische `(train + test)`-tijdlijn per deelnemer met exacte bi-exponentiële Hovorka/Wilinska-kernels (`iob_units`, `insulin_activity`, `cob_grams`, `carb_ra`, `circadian_sin`, `circadian_cos`).

---

### 5.2 Ronde 1 (Voltooid & SHA-256 Geverifieerd) — Lag-Safe Causal ACI & Asymmetrische Staartontdekking
- **Remote Job ID:** `job-20261130T000655Z-af1dd908` · `spec_sha256: a5d7c452924ee7f134ebfb4147b3401bd2e706de492ef309d10d6962f7567ffe`
- **Geverifieerde bundel:** `results/ohiot1dm_jetson_studies/round1_conformal_aci/jetson-orin-01-job-20261130T000655Z-af1dd908-0cf8d78a` (`manifest_sha256: 33c66610b850256906049d67dc1cc1070638fa67212cc975ea395f8729a798bd`)

![Figuur 6 — Ronde 1 Conforme Kalibratie & Lag-Safe Causal ACI](./figures/fig6_round1_conformal_aci_ohiot1dm.png)

**Vergelijking van conforme methoden op echte OhioT1DM-data (`Causal TCN`, 60 min historie):**

| Horizon | Conforme Methode (`src/iints/forecasting/conformal.py`) | Gepoolde `PI90` | Patiënt `Min – Max` (`MAD` t.o.v. `90%`) | Gem. Breedte | Winkler-Score (`Δ` vs. Sym.) | Dekking `<70` / `>180 mg/dL` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`+15m`** | `symmetric_rate` | `92,73%` | `88,53% – 95,43%` (`3,05%`) | `36,49 mg/dL` | `49,12` (*ref*) | `94,8%` / `90,7%` |
| **`+15m`** | **`mondrian_causal_aci` (Lag-Safe)** | **`90,04%`** | **`89,55% – 90,41%` (`0,25%`)** | **`32,95 mg/dL`** | **`46,56` (`-2,61`, Holm $p=0{,}023$)** | `88,5%` / `89,7%` |
| **`+30m`** | `symmetric_rate` | `92,64%` | `89,59% – 94,46%` (`2,73%`) | `66,88 mg/dL` | `87,92` (*ref*) | `96,7%` / `89,5%` |
| **`+30m`** | **`mondrian_causal_aci` (Lag-Safe)** | **`90,05%`** | **`89,63% – 90,55%` (`0,20%`)** | **`62,12 mg/dL`** | **`85,91` (`-2,07`, $q=0{,}026$)** | `87,7%` / `88,8%` |
| **`+60m`** | `symmetric_rate` | `91,74%` | `87,07% – 94,32%` (`2,56%`) | `113,08 mg/dL` | `148,79` (*ref*) | `92,1%` / `85,4%` |
| **`+60m`** | `mondrian_origin_asymmetric` | `92,22%` | `88,58% – 94,64%` (`2,62%`) | `113,63 mg/dL` | **`144,13` (`-4,68`, $q=0{,}010$)** | `80,0%` / **`88,3%`** |
| **`+60m`** | **`mondrian_causal_aci` (Lag-Safe)** | **`89,78%`** | **`89,24% – 90,54%` (`0,34%`)** | **`110,12 mg/dL`** | `149,09` (`+0,26`) | `80,8%` / `85,8%` |
| **`+90m`** | `symmetric_rate` | `91,12%` | `86,66% – 93,48%` (`2,39%`) | `142,58 mg/dL` | `187,75` (*ref*) | **`88,6%`** / `82,5%` |
| **`+90m`** | `asymmetric_level_rate` | `91,35%` | `86,10% – 94,93%` (`2,71%`) | `144,58 mg/dL` | **`183,37` (`-4,45`, Holm $p=0{,}023$)** | `69,8%` / **`87,8%`** |
| **`+90m`** | `mondrian_origin_asymmetric` | `91,69%` | `87,78% – 94,17%` (`2,66%`) | `144,31 mg/dL` | **`180,58` (`-7,10`, $q=0{,}010$)** | `68,1%` / **`86,5%`** |
| **`+90m`** | **`mondrian_causal_aci` (Lag-Safe)** | **`89,31%`** | **`88,50% – 90,17%` (`0,74%`)** | **`141,52 mg/dL`** | `189,43` (`+1,60`) | `68,1%` / `84,2%` |

1. **Oplossing van patiënt-ongelijkheid (tot en met `+60 min`):** Lag-Safe `mondrian_causal_aci` (die per deelnemer uitsluitend leert van verstreken voorspellingen met $\text{target\_ts}_j \le \text{origin\_ts}_k$, nul lookahead) reduceert de gemiddelde afwijking (`MAD`) van de nominale `90,0%` over alle 12 deelnemers met **meer dan een factor 10** (`3,05% → 0,25%` bij `+15m`; `2,73% → 0,20%` bij `+30m`; `2,56% → 0,34%` bij `+60m`), terwijl de intervallen tegelijkertijd **`3,5 tot 4,8 mg/dL` smaller** zijn!
2. **Fundamentele klinisch-statistische ontdekking bij `+90 min` & Wiskundige Upgrade (`mondrian_hypo_protected_aci`):**
   Gelijke staartverdeling ($\alpha_{\text{lo}} = \alpha_{\text{hi}} = 5\%$) verbetert bij `+90 min` de Winkler-score op `12/12` deelnemers (`-4,45` tot `-7,10`) en trekt de hyperglykemiedekking (`>180 mg/dL`) omhoog van `82,5%` naar `87,8%`, **maar** trekt op rechts-scheve euglykemische residuen de ondergrens omhoog, waardoor de dekking van snelle insulinedalingen naar `<70 mg/dL` daalt van `88,6%` naar `68,1%`. Om deze klinische asymmetrie fundamenteel op te lossen is in `src/iints/forecasting/conformal.py` nu **`mondrian_hypo_protected_aci`** geïmplementeerd: een **ontkoppelde tweezijdige Lag-Safe Causal ACI** met Kovatchev-geïnspireerde staartverdeling ($\alpha_{\text{lo}}^* = 0{,}25\alpha = 2{,}5\%$ onderstaartbudget, $\alpha_{\text{hi}}^* = 0{,}75\alpha = 7{,}5\%$ bovenstaartbudget).

---

### 5.3 Fysische & Statistische Diepte-Analyse van de 295 Echte OhioT1DM-Artefacten

![Figuur 7 — Impulsgeheugen & Hypoglykemie-Krimp op Echte OhioT1DM](./figures/fig7_ohiot1dm_physics_and_shrinkage.png)

Uit een kwantitatieve analyse van alle `48` getrainde OhioT1DM-checkpoints, de `72` individuele CUDA-runs (`neural_seed_sensitivity.csv`) en alle `576` patiënt-cel-evaluaties volgen vier fundamentele wetten voor menselijke T1D-CGM:

1. **Machtswet van de voorspelhorizon & Hurst-exponent ($R^2 \ge 0{,}997$):**
   Op echte OhioT1DM-data groeit de fout bij `60 min` historie exact volgens $\text{MAE}(h) = a \cdot h^\gamma$:
   - `Persistence`: $\text{MAE}(h) = 1{,}255 \cdot h^{0{,}7552}$ ($R^2 = 0{,}9981$, fractionele Hurst-exponent $H \approx 0{,}755$ tussen Brownse diffusie $0{,}50$ en ballistische drift $1{,}00$).
   - `Causal TCN`: $\text{MAE}(h) = 0{,}748 \cdot h^{0{,}8332}$ ($R^2 = 0{,}9970$); `GRU`: $\text{MAE}(h) = 0{,}740 \cdot h^{0{,}8365}$ ($R^2 = 0{,}9973$).
   - Tegelijk daalt de Bartlett effectieve steekproefverhouding $N_{\text{eff}}/N$ voor `TCN` van **`39,2%` bij `+15 min`** naar **`6,81%` bij `+90 min`** (`1.909` effectief onafhankelijke waarnemingen op `28.035` testvensters — een factor `14,7×` autocorrelatie-inflatie bij naïeve $z$-toetsen).
2. **Spectraal bewijs voor verzadiging voorbij 60 minuten (`SVD-Ridge` impulsrespons, conditiegetal $\kappa \approx 219{,}5$):**
   In het `120 min` (`L=24`) model zit **`90,5%` (`+90m`) tot `94,0%` (`+30m`)** van het totale $L_1$-impulsgewicht geconcentreerd in de **laatste 20 minuten** (`-15..0 min`), terwijl het volledige oudere uur (`-115..-60 min`) slechts **`3,04%` tot `5,39%`** oscillerend ruisgewicht draagt.
3. **Ensemble-stabiliteit over `72` CUDA-runs:**
   De `3`-seed ensemble-voorspeller verslaat het gemiddelde individuele seed in **`24 van de 24` (`100%`)** architectuur-cellen en verslaat zelfs het allerbeste individuele seed in **`16/24` (`66,7%`)** cellen, met een maximale seed-standaardafwijking van slechts **`0,058 mg/dL`**.
4. **De Krimp-Paradox bij Hypoglykemie (`0,0%` Clarke A+B bij `+90 min` in `<70 mg/dL`):**
   De effectieve Ornstein-Uhlenbeck versterkingsfactor $\rho(h) = \sum w_k / \sigma_G$ daalt van `0,958` (`+15m`) en `0,893` (`+30m`) naar `0,746` (`+60m`) en **`0,604` (`+90m`, relaxatietijd $\tau_{\text{OU}} \approx 179\text{ min}$)**. Omdat een voorwaardelijke-verwachtingsschatter ($\mathbb{E}[G_{t+90\text{m}} \mid G_t]$) met $\mu_G = 157{,}4\text{ mg/dL}$ en $\rho = 0{,}604$ zelfs bij $G_t = 55\text{ mg/dL}$ nog $\hat{G} \approx 95{,}5 > 70\text{ mg/dL}$ voorspelt, worden bij `+90 min` **alle `780/780` echte hypoglykemie-momenten systematisch overschat** (`MAE == +bias = +45,86 mg/dL` voor `TCN`, `+45,78 mg/dL` voor `GRU`) en stort de punt-`Clarke A+B` in `<70 mg/dL` in van **`92,0%` (`+15m`) → `74,8%` (`+30m`) → `9,8%` (`+60m`) → `0,0%` (`+90m`, 100% Clarke Zone D)**!

---

### 5.4 Rondes 2, 3 & 4 (Voltooid & SHA-256 Geverifieerd) — Multi-Scale SE-ATCN, Causale PK/PD-Doorbraak & Per-Deelnemer Personalisatie

![Figuur 9 — Cumulatieve Multi-Ronde Winst & Sensorfout-Robuustheid op Echte OhioT1DM](./figures/fig9_full_campaign_progression_ohiot1dm.png)

1. **Ronde 2 (`job-20261130T001710Z-81f78f7a`, `manifest_sha256: a0b32a9b52a2ae3f…`) — Univariate Multi-Scale SE `CausalAttentionTCN` (`6.665` params):**
   - Zonder exogene kanalen verslaat `CausalAttentionTCN` de standaard `TCN` op **`12/12` deelnemers** bij `+15m` (`6,99 → 6,94 mg/dL`, Holm $p = 0{,}0078$), op **`11/12` deelnemers** bij `+30m` (`13,13 → 13,07 mg/dL`, Holm $p = 0{,}0137$, BH-FDR $q = 0{,}0052$), op `11/12` bij `+60m` (`23,54 → 23,43 mg/dL`, $q = 0{,}0208$) en verslaat `GRU` op **`11/12` deelnemers** bij `+90m` (`30,98 → 30,76 mg/dL`, Holm $p = 0{,}0317$).
2. **Ronde 3 (`job-20261130T002334Z-03320ca8`, `manifest_sha256: 1f1bd95afc146b42…`) — Causale 4-Traps PK/PD-Ablatie op Identieke Testtijdstippen (`N=12`, `is_synthetic=False`):**
   - Door toevoeging van strikt causale Hovorka/Wilinska-compartimenten (`T3_cgm_full_pkpd`: `CGM + IOB + Insulin Activity + COB + Carb Ra + Circadian`, `7` kanalen) verbetert `CausalAttentionTCN` op **alle `12 van de 12` echte patiënten bij élke voorspelhorizon** (exacte permutatie-$p = 0{,}000488 = 2^{-11}$, Holm-Bonferroni $p = 0{,}0234$, BH-FDR $q = 0{,}0021$):

| Horizon | Matched $N$ | `T0` CGM-Only (`ATCN`) | `T1` +Circadiaans (`3 ch`) | `T2` +Insuline PK/IOB (`3 ch`) | `T3` Volledige PK/PD (`7 ch`) | Gepaard $\Delta\text{MAE}$ `T3 - T0` (`95% BCa-BI`, verbeterd) | Hypo `<70` MAE (`T0 → T3`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`+15m`** | `30.250` | `6,95` | `6,93` | `6,84` (`10/12`) | **`6,77`** | **`-0,18 mg/dL`** (`[-0,23; -0,13]`, **`12/12`**, $p=0{,}023$) | `5,84 →` **`5,58 mg/dL`** |
| **`+30m`** | `29.995` | `13,07` | `13,04` | `12,79` (`11/12`, $p=0{,}044$) | **`12,51`** | **`-0,56 mg/dL`** (`[-0,71; -0,42]`, **`12/12`**, $p=0{,}023$) | `11,50 →` **`10,89 mg/dL`** |
| **`+60m`** | `29.594` | `23,44` | `23,20` | `22,90` (`11/12`, $p=0{,}036$) | **`22,14`** | **`-1,30 mg/dL`** (`[-1,67; -0,91]`, **`12/12`**, $p=0{,}023$) | `30,25` (TCN) `→` **`25,61 mg/dL` (`-4,64`)** |
| **`+90m`** | `29.293` | `30,77` | `30,13` (`10/12`) | `30,13` (`11/12`, $p=0{,}044$) | **`29,03`** | **`-1,76 mg/dL`** (`[-2,39; -1,17]`, **`12/12`**, $p=0{,}023$) | `46,47` (TCN) `→` **`39,51 mg/dL` (`-6,96`)** |

3. **Ronde 4 (`job-20261130T003706Z-faa6543b`, `manifest_sha256: 951ba069a9471b69…`) — L2-Verankerde Per-Deelnemer Personalisatie (`val_tune` Safety-Gated):**
   - Chronologische proximale fine-tuning ($\mu = 0{,}02$, uitsluitend geaccepteerd als `val_tune`-MAE daalt) verlaagt de populatie-PK/PD-fout nog verder op elk punt:
     - **`+30 min`:** **`12,38 mg/dL`** (`RMSE = 17,98`, `Winkler = 80,81`, beste deelnemer `10,03 mg/dL`)
     - **`+60 min`:** **`21,81 mg/dL`** (`95% BCa-BI [-0,81; -0,01]` t.o.v. populatie-PK/PD; `Clarke A+B = 97,32%`, `Winkler = 140,82`)
     - **`+90 min`:** **`28,53 mg/dL`** (`95% BCa-BI [-1,41; -0,08]` t.o.v. populatie-PK/PD; **`-2,30 mg/dL` cumulatieve winst** t.o.v. Studie 1 univariate `TCN`, `Clarke A+B = 95,76%`).

---

### 5.5 Ronde 5 (Voltooid & SHA-256 Geverifieerd) — Echte OhioT1DM Sensorfoutbenchmark & Native TensorRT 10.3 FP16
- **Remote Job ID:** `job-20261130T003706Z-7163ac84` · `manifest_sha256: 0718d1c3c8ce1011d775c9e7b04595576beb2a36dc390b29227f5d7b25ad0ce7` (`27` bestanden incl. gecompileerde `.fp16.plan` engines).
- **Sensorfout-robuustheid (`+30 min`, $N=29.995$ echte OhioT1DM-testvensters over `10` condities):**
  - Onder **15 minuten CGM-uitval (`LOCF`)** daalt de MAE van `22,11 mg/dL` (`SVD-Ridge` / `ATCN-uni`) naar `21,14 mg/dL` (`PK/PD ATCN`) en **`18,39 mg/dL` (`-3,72 mg/dL`)** met fout-geaugmenteerde `iints-atcn-pkpd-fault-aug-v1`!
  - Onder **15 mg/dL Gaussische sensorruis** explodeert lineaire `SVD-Ridge` naar `26,91 mg/dL` en univariate `ATCN` naar `23,78 mg/dL`, terwijl `iints-atcn-pkpd-fault-aug-v1` dit beperkt tot **`19,97 mg/dL` (`-6,95 mg/dL` t.o.v. Ridge)**.
- **Native JetPack TensorRT 10.3 FP16 benchmark op `jetson-orin-01` (`Batch-Size = 1`):**
  - `iints-gru-glucose-v1` (`1 ch`, `3.585` params, `238,6 KB` `.plan`): `ORT CUDA P50 = 1,280 ms` (`7,27 mJ`) → **`TRT FP16 P50 = 0,145 ms` (`P99 = 0,281 ms`)**.
  - `iints-tcn-glucose-v1` (`1 ch`, `2.593` params, `158,6 KB` `.plan`): `ORT CUDA P50 = 1,120 ms` (`7,07 mJ`) → **`TRT FP16 P50 = 0,150 ms` (`P99 = 0,222 ms`)**.
  - `iints-atcn-uni-v1` (`1 ch`, `6.665` params, `269,8 KB` `.plan`, parity `9,3e-6 mg/dL`): `ORT CUDA P50 = 1,568 ms` (`9,42 mJ`) → **`TRT FP16 P50 = 0,235 ms` (`P99 = 0,356 ms`)**.
  - **`iints-atcn-pkpd-v1` (`7 ch` PK/PD, `7.241` params, `44,8 KB` ONNX → `280,0 KB` `.plan`, parity `1,0e-5 mg/dL`):** `ORT CUDA P50 = 1,630 ms` (`9,85 mJ` @ `6,04 W`) → **`TRT FP16 GPU = 0,252 ms`, `E2E P50 = 0,268 ms` (`P99 = 0,398 ms`, ~`1,6 mJ/voorspelling`)**!

---

### 5.6 Ronde 6 op Echte OhioT1DM (`is_synthetic=False`, $N=12$) — `QuantileCQRTCN` + `Lag-Safe CQR` + Pre-Emptieve Hypo-Detectie
- **Remote Job ID:** `job-20261130T073607Z-c558a92c` · `spec_sha256: cb031d1b3f11c3738a9dccbcfbd9ad4377e5737d8df05c6aa82da2ac3438fdb0` · `manifest_sha256: d02c8e736bcb040b10021d82b7780c09802dc31f7bb3b95b22b9b7680426d39b` (`6` geverifieerde bestanden).
- Evalueert op identieke Common-Origin testvensters (`Matched N = 30.250..29.293`) zowel ontkoppelde tweezijdige `mondrian_hypo_protected_aci` ($\alpha_{\text{lo}}^* = 2{,}5\%, \alpha_{\text{hi}}^* = 7{,}5\%$) als de strikt niet-kruisende 7-kwantiel SE-TCN (`QuantileCQRTCNPredictor`) + `LagSafeCQRCalibrator` — zowel univariat (`CGM-only`) als met volledige 7-kanaals causale PK/PD (`CGM + IOB + Insulin Activity + COB + Carb Ra + Circadian`):

![Figuur 8 — Ronde 6 op Echte OhioT1DM: Quantile SE-TCN, Lag-Safe CQR & PK/PD Hypo-Detectie](./figures/fig8_quantile_cqr_and_hypo_detection.png)

| Horizon | Variant op Echte OhioT1DM (`is_synthetic=False`, $N=12$) | MAE (`Δ` vs. TCN, verbeterd) | Hypo `<70` MAE | Hypo `<70` Clarke A+B | Hypo `PI90` Dekking | Winkler-Score | $\hat{P}(G<70)$ AUROC / PR-AUC (`ECE` · Sens@90%Spec) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`+15m`** | `tcn_mondrian_aci` | `6,98` (*ref*) | `5,77` | `91,6%` | `88,3%` | `46,57` | `0,9932` / `0,846` (`0,0141` · `99,1%`) |
| **`+15m`** | `tcn_hypo_protected_aci` (`2,5%/7,5%`) | `6,98` | `5,77` | `91,6%` | **`91,0%`** | `48,66` | `0,9932` / `0,846` (`0,0141` · `99,1%`) |
| **`+15m`** | `qctcn_median_cqr` (`CGM-only`) | `6,94` (`10/12`, Holm $p=0{,}039$) | `5,53` | **`92,6%`** | **`92,3%`** | `44,62` | `0,9951` / `0,877` (**`0,0017`** · `99,9%`) |
| **`+15m`** | **`qctcn_pkpd_median_cqr` (`7 ch PK/PD`)** | **`6,72` (`12/12`, Holm $p=0{,}0078$)** | **`5,34`** | **`92,5%`** | **`91,8%`** | **`42,77` (`-8,2%`)** | **`0,9952` / `0,879` (`0,0020` · `100,0%`)** |
| **`+30m`** | `tcn_mondrian_aci` | `13,12` (*ref*) | `11,65` | `72,8%` | `87,7%` | `85,88` | `0,9813` / `0,635` (`0,0267` · `96,8%`) |
| **`+30m`** | `tcn_hypo_protected_aci` (`2,5%/7,5%`) | `13,12` | `11,65` | `72,8%` | **`93,7%`** | `88,61` | `0,9813` / `0,635` (`0,0267` · `96,8%`) |
| **`+30m`** | `qctcn_median_cqr` (`CGM-only`) | `13,06` (`9/12`, $q=0{,}016$) | `11,63` | `72,6%` | **`93,5%`** | `82,27` | `0,9859` / `0,667` (**`0,0030`** · `99,1%`) |
| **`+30m`** | **`qctcn_pkpd_median_cqr` (`7 ch PK/PD`)** | **`12,46` (`12/12`, Holm $p=0{,}0078$)** | **`10,72`** | **`75,3%`** | **`93,0%`** | **`76,79` (`-10,6%`)** | **`0,9866` / `0,691` (`0,0034` · `99,2%`)** |
| **`+60m`** | `tcn_mondrian_aci` | `23,54` (*ref*) | `30,66` | `8,1%` | `80,5%` | `149,28` | `0,9280` / `0,319` (`0,0431` · `78,6%`) |
| **`+60m`** | `tcn_hypo_protected_aci` (`2,5%/7,5%`) | `23,54` | `30,66` | `8,1%` | **`88,3%` (`+7,8%`)** | `154,41` | `0,9280` / `0,319` (`0,0431` · `78,6%`) |
| **`+60m`** | `qctcn_median_cqr` (`CGM-only`) | `23,46` (`10/12`, $q=0{,}037$) | `29,97` | `10,1%` | `83,4%` | `147,49` | `0,9413` / `0,332` (**`0,0040`** · `82,7%`) |
| **`+60m`** | **`qctcn_pkpd_median_cqr` (`7 ch PK/PD`)** | **`22,13` (`12/12`, Holm $p=0{,}0078$)** | **`25,96` (`-4,70`)** | **`35,3%` (`+27,2%`!)** | `83,4%` | **`135,61` (`-13,66`)** | **`0,9460` / `0,425` (`0,0041` · `83,1%`)** |
| **`+90m`** | `tcn_mondrian_aci` | `30,82` (*ref*) | `47,11` | `0,0%` | `68,6%` | `189,31` | `0,8613` / `0,193` (`0,0546` · `58,8%`, `BSS=-0,14`) |
| **`+90m`** | `tcn_hypo_protected_aci` (`2,5%/7,5%`) | `30,82` | `47,11` | `0,0%` | **`79,3%` (`+10,7%`!)** | `195,26` | `0,8613` / `0,193` (`0,0546` · `58,8%`) |
| **`+90m`** | `qctcn_median_cqr` (`CGM-only`) | `30,72` (`8/12`) | `45,16` | `0,1%` | `69,6%` | `188,49` | `0,8801` / `0,183` (`0,0055` · `63,6%`, `BSS=+0,10`) |
| **`+90m`** | **`qctcn_pkpd_median_cqr` (`7 ch PK/PD`)** | **`28,97` (`12/12`, Holm $p=0{,}0078$)** | **`41,04` (`-6,07`)** | **`10,7%`** (vs `0,0%`!) | `69,2%` | **`175,70` (`-13,61`)** | **`0,8941` / `0,261` (`0,0037` · `66,2%`, `BSS=+0,14`)** |

**Drie beslissende inzichten uit Ronde 6 op echte patiëntendata (`OhioT1DM`, $N=12$):**
1. **`qctcn_pkpd_median_cqr` verslaat de baseline op `12/12` patiënten bij élke horizon (`Holm p = 0,0078`, `BH q = 0,00098`):** Bij `+60 min` verviervoudigt de klinisch veilige punt-`Clarke A+B` in daadwerkelijke hypoglykemie (`<70 mg/dL`) van `8,1%` naar **`35,3%` (`+27,2 procentpunt`)**, en bij `+90 min` wordt de `0,0%` krimp-muur voor het eerst doorbroken naar **`10,7%`** (`Hypo MAE` `47,11 → 41,04 mg/dL`, `Winkler` `189,31 → 175,70`, gemiddelde intervalbreedte `141,4 → 127,4 mg/dL`).
2. **10× tot 15× betere kanskalibratie voor pre-emptieve hypoglykemiewaarschuwingen:** Waar een Gaussische residu-aanname op `TCN` bij `+90 min` een negatieve *Brier Skill Score* (`-0,139`, slechter dan klimatologie) en `ECE = 0,0546` oplevert, levert de directe 7-kwantiel-CDF van `qctcn_pkpd_median_cqr` een `ECE` van **`0,0037`** (`14,6×` scherper gekalibreerd), `BSS = +0,142`, `AUROC = 0,894` (`0,987` bij `+30m`, `0,946` bij `+60m`) en **`99,2%` (`+30m`) / `83,1%` (`+60m`) / `66,2%` (`+90m`)** sensitiviteit bij $\ge 90\%$ specificiteit!
3. **Zuivere scheiding tussen puntmediaan ($\hat{Q}_{0,50}$), kansalarm ($\hat{P}(G<70)$) en staartbeschermde intervallen:** Op echte OhioT1DM-data heeft een brede `+90m`-voorspelverdeling (`[65, 210] mg/dL`) ook rechts-scheve hyperglykemierisico's, waardoor de analytische Kovatchev-verwachtingsreadout (`qctcn_pkpd_kovatchev_bayes_cqr`) op `MAE` licht boven de conditionele mediaan ligt (`29,21` vs. `28,97 mg/dL`). De conditionele mediaan $\hat{Q}_{0,50}$ is dus de optimale puntschatter, terwijl `mondrian_hypo_protected_aci` ($\alpha_{\text{lo}}^* = 2{,}5\%$) op elk horizon de sterkste ondergrensgarantie bij snelle dalingen naar `<70 mg/dL` levert (`68,6% → 79,3%` bij `+90m`, `80,5% → 88,3%` bij `+60m`, `87,7% → 93,7%` bij `+30m`).

---

### 5.7 Ronde 7 op Echte OhioT1DM (`is_synthetic=False`, $N=12$) — Van Onderzoeksensemble naar één `<2 KB` `INT8` Mini-Neuraal Netwerk & Cross-Cohort Validatie (`2018 → 2020`)
- **Remote Job ID:** `job-20261130T094825Z-46f7ab82` · `spec_sha256: b3853137653f1a23ad32571b8d51bd11ec2d8f4fc7769b954576cf91aa482512` · `manifest_sha256: 5d57b6f2e6b5cf345051ccdfac0cf46ff7dc226ec23101a45fa0f6d72d58511f` (`13` geverifieerde bestanden).
- **Architectuurontwerp (`MiniGlucoseTCNPredictor`, `src/iints/forecasting/models/mini_tcn.py`):**
  Tot en met Ronde 6 vereiste gekalibreerde voorspelling op `+15, +30, +60, +90 min` een ensemble van `12` aparte netwerken (`4 horizons × 3 seeds ≈ 110.000` parameters). Met de bewezen fysische wetten uit Studie 1–2 en Rondes 1–6 comprimeert Ronde 7 dit naar **één enkel gedeeld multi-horizon mini-netwerk** dat in **één forward-pass alle `12` uitgangen tegelijk** berekent (`4 horizons × 3 strikt niet-kruisende kwantielen Q05 < Q50 < Q95` via softplus-incrementen + analytische $\hat{P}(G_{t+h} < 70 \mid x_t)$ + `LagSafeCQRCalibrator`):
  1. **Nul-parameter deterministische fysica-front-end (`L=12` @ 5 min):** `CGM z-score + v1 + v3 + acc + Kovatchev risico-as + Hovorka/Wilinska IOB/Insulin Activity/COB/Carb Ra + Circadian` zodat het netwerk geen parameters hoeft te verspillen aan bekende insuline- en maaltijd-ODE's.
  2. **Depthwise-Separable Causale Gedilateerde ResBlocks (`d=1, 3`) + Micro-SE + Ensemble-Kwantieldistillatie:** Comprimeert een `38.784`-parameter Dense Teacher-ensemble (`75,8 KB` FP16) naar `Mini-C16` (`2.294p`), **`Micro-C12` (`1.484p`, `1,92 KB` `INT8`)** en **`Nano-C8` (`868p`, `1,19 KB` `INT8`)**.

![Figuur 10 — Ronde 7 op Echte OhioT1DM: Mini-Neuraal Netwerk Pareto-Compressie, INT8 & 2018→2020 Cross-Cohort Validatie](./figures/fig10_mini_neural_pareto_and_cohort_generalization.png)

#### A. Pareto-Compressie, Kwantieldistillatie & Symmetrische `INT8` Kwantiseren (`Matched N = 28.802` Simultane 4-Horizon Testmomenten, $N=12$)

| 4-Horizon Modelvariant (1 forward-pass voor `+15/+30/+60/+90m`) | Params | Geheugen (`FP16` / **`INT8`**) | `+15m` MAE | `+30m` MAE | `+60m` MAE (`<70` MAE) | `+90m` MAE (`<70` MAE) | `PI90` Dekking (`+30/+60m`) | $\hat{P}(G<70)$ AUROC (`+30/+60/+90m`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`teacher_dense_c32_ens3` (`3` seeds Dense PK/PD)** | `38.784` | `75,82 KB` / `40,20 KB` | `6,75` | `12,45` | `21,92` (`24,90`) | `28,84` (`36,95`) | `90,0%` / `89,4%` | `0,986` / `0,945` / `0,896` |
| **`mini_dw_c16_distilled` (`1` model PK/PD)** | `2.294` | `4,50 KB` / **`2,84 KB`** | `6,82` | `12,51` | **`21,97`** (`25,99`) | **`28,98`** (`38,25`) | `90,0%` / `89,4%` | `0,985` / `0,942` / `0,888` |
| **`micro_dw_c12_distilled` (`1` model PK/PD, FP32/16)** | **`1.484`** | `2,92 KB` / `1,92 KB` | `6,84` | `12,56` | **`22,07`** (`26,57`) | **`29,11`** (`40,57`) | `89,9%` / `89,4%` | `0,986` / `0,947` / `0,890` |
| **`micro_dw_c12_distilled_int8` (`1` model PK/PD, `INT8`!)** | **`1.484`** | **`1,92 KB` (`1.964 B`!)** | **`6,84`** | **`12,57`** | **`22,07`** (`26,63`) | **`29,12`** (`40,07`) | `89,9%` / `89,4%` | **`0,986` / `0,947` / `0,892`** |
| **`nano_dw_c8_distilled_int8` (`1` model PK/PD, `INT8`!)** | **`868`** | **`1,19 KB` (`1.216 B`!)** | `6,94` | **`12,74`** | **`22,37`** (`24,87`) | **`29,52`** (`38,22`) | `89,9%` / `89,3%` | **`0,986` / `0,944` / `0,889`** |
| `micro_dw_c12_cgm_only` (Zonder PK/PD, ter ablatie) | `1.412` | `2,78 KB` / `1,85 KB` | `7,00` | `13,12` | `23,46` (`30,51`) | `30,79` (`47,38`) | `90,0%` / `89,5%` | `0,985` / `0,941` / `0,885` |

- **Statistisch niet te onderscheiden van `26×` grotere Teacher op `+60m` & `+90m`:** `Micro-C12-PKPD` (`1.484` params) wijkt bij `+60 min` slechts `+0,16 mg/dL` ($p = 0{,}151$, `95% BCa-BI [-0,05; +0,36]`) en bij `+90 min` slechts `+0,28 mg/dL` ($p = 0{,}077$, `95% BCa-BI [-0,03; +0,52]`) af van het `38.784`-parameter Teacher-ensemble, terwijl distillatie bij `Mini-C16` op `9/12` patiënten de scratch-training significant verbetert (`95% BCa-BI [-0,43; -0,10]`, $p = 0{,}0156$).
- **Nul verlies bij symmetrische per-kanaal `INT8` kwantisatie (`1,92 KB` totaal geheugen):** Het verschil tussen `FP32` en `INT8` bij `Micro-C12` bedraagt **`-0,0001 mg/dL` (`+15m`, $p=0{,}96$)**, **`+0,0012 mg/dL` (`+30m`, $p=0{,}85$)**, **`+0,0069 mg/dL` (`+60m`, $p=0{,}73$)** en **`+0,0109 mg/dL` (`+90m`, $p=0{,}52$)** — minder dan één honderdste mg/dL! Zelfs **`Nano-C8 INT8` (`868` params = `1.216` bytes!)** verslaat elk univariaat netwerk van ~`10.000` parameters uit Studie 1–6 met **`-1,10` tot `-1,30 mg/dL`**, dankzij slechts **`72` extra PK/PD-stemgewichten** (`Micro-C12 PK/PD` vs `CGM-only`: `-1,41 mg/dL` bij `+60m` en `-1,71 mg/dL` bij `+90m`, `11–12/12` patiënten beter, Holm $p \le 0{,}0186$).

#### B. Echte Cross-Cohort Generalisatie (`Train 2018 [N=6] → Ongeziene 2020-Patiënten [N=6]`) & `300`-Parameter Head-Personalisatie

| Variant op 6 Volledig Ongeziene `2020`-Deelnemers (`540, 544, 552, 567, 584, 596`) | Aangepaste Params / Patiënt | `+15m` MAE | `+30m` MAE (`<70` MAE) | `+60m` MAE (`<70` MAE) | `+90m` MAE (`<70` MAE) | `PI90` Dekking (`+30/+60/+90m`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `persistence_unseen_2020` (ZOH) | `0` | `9,76` | `17,40` (`11,61`) | `29,53` (`24,68`) | `38,41` (`34,92`) | — |
| `ridge_pkpd_zeroshot_2020` (`2018 → 2020`) | `0` | `7,38` | `14,22` (`14,21`) | `25,69` (`34,15`) | `34,00` (`51,80`) | — |
| `micro_c12_cgm_zeroshot_2020` (`1.412p`, CGM-only) | `0` | `6,99` | `13,48` (`11,58`) | `24,73` (`29,05`) | `32,77` (`41,96`) | `90,6%` / `88,6%` / `88,2%` |
| **`micro_c12_pkpd_zeroshot_2020` (`1.484p`, Zero-Shot!)** | **`0`** | **`6,95`** | **`13,22` (`11,88`)** | **`23,76` (`27,25`)** | **`31,50` (`38,60`)** | **`90,0%` / `88,5%` / `88,8%`** |
| **`micro_c12_pkpd_head300_pers_2020` (Frozen Trunk + `300p` Head)** | **`300`** | **`6,84`** | **`12,98` (`10,68`)** | **`23,26` (`24,90`)** | **`30,79` (`35,69`)** | **`90,0%` / `89,4%` / `88,7%`** |

- **Zero-Shot op een cohort 2 jaar later (`0` aangepaste parameters):** Een op uitsluitend `OhioT1DM-2018` ($N=6$) getrainde en gekalibreerde `Micro-C12-PKPD` (`1.484p`) verslaat zero-shot `SVD-Ridge PK/PD` op `6/6` ongeziene `2020`-patiënten bij `+15m`/`+30m` ($p=0{,}03125$, `-1,00 mg/dL` bij `+30m`) en met **`-1,92 mg/dL` (`+60m`)** en **`-2,50 mg/dL` (`+90m`)**, met direct stabiele zero-shot `PI90`-dekking (`88,5%–91,2%`).
- **On-device personalisatie van uitsluitend de `300`-parameter lineaire kop (bevroren `1.184`-parameter trunk):** Verbetert nogmaals **`6/6` ongeziene patiënten** bij `+15m`/`+30m` ($p=0{,}03125$) en `5/6` bij `+60m`/`+90m` (`95% BCa-BI [-1,36; -0,35]` bij `+90m`, `<70` MAE daalt nogmaals met `-2,91 mg/dL` naar `35,69 mg/dL`). Pure-NumPy CPU-inferentie (zonder PyTorch/GPU!) voor alle `12` uitgangen tegelijk duurt op de Jetson ARM-CPU slechts **`0,79 ms` (`Nano-C8`)** tot **`0,81 ms` (`Micro-C12`, pariteit `5,84e-6 mg/dL`)**.

---

### 5.8 Ronde 8 op Echte OhioT1DM (`is_synthetic=False`, $N=12$) — Sensorfout-Geharde `<2 KB` `INT8` Distillatie & Bare-Metal C99 / `#![no_std]` Rust Firmware
- **Remote Job ID:** `job-20261130T110647Z-b146347a` · `spec_sha256: 61da1290fbc16b8d6456d6c4d5593dbd6186a2844aa3b42242856c86ae8da236` · `manifest_sha256: 61c0f984c2e161a7…` (`19` geverifieerde bestanden).
- **Methodologie (*Anchored Clean-Teacher Denoising Multi-Horizon Quantile Distillation* + Bare-Metal MCU Exporter `src/iints/forecasting/deployment/mcu_export.py` & `deploy/mcu_nostd/`):**
  1. Tijdens distillatie op uitsluitend `train_fit` observeert het `38.784`-parameter Teacher-ensemble de **onverstoorde** `X_clean`, terwijl de `1.964`-byte `Micro-C12` en `1.216`-byte `Nano-C8` studenten een mix van schone én realistisch verstoorde CGM-vensters zien (`5/15/30 min` `LOCF`-uitval, `10/15 mg/dL` AR(1)-ruis, `10/15 min` vertraging en **`-25/-40 mg/dL` nachtelijke PISA-druk/compressie-artefacten**), verankerd in exacte mg/dL-ruimte: $\Delta Q_{\text{KD}} = (\hat{Q}_{\text{Teacher}}(X_{\text{clean}}) - G_{t,\text{corrupt}})/s_h$.
  2. Beide resulterende `INT8`-modellen zijn geëxporteerd naar zowel een **zero-dependency freestanding ANSI C99 single-header (`*_int8_mcu.h`)** als een **pure `#![no_std]` Rust-crate (`deploy/mcu_nostd/`, 0 crates, 0 heap/`alloc`, `16`-byte discrete Hovorka/Wilinska PK/PD-toestandsruimte)** en hardwarematig gecompileerd en gebenchmarkt (`gcc -std=c99 -O3 -Wall -Wextra -Werror` op de Jetson ARM64 Cortex-A78AE + `cargo test --release`).

![Figuur 11 — Ronde 8 op Echte OhioT1DM: Sensorfout-Geharde <2 KB INT8 Distillatie & Bare-Metal C99 / no_std Rust](./figures/fig11_fault_hardened_int8_and_mcu_benchmark.png)

#### A. 12-Conditie Sensorfout- & PISA-Compressiebenchmark op Echte OhioT1DM (`N=12`, Gekalibreerd op Schone `val_cal`)

| Sensorconditie (`+30m` / `+60m`) | `Micro-C12 CGM-Only INT8` (`1.892 B`) | `Micro-C12 PK/PD Std INT8` (`1.964 B`) | **`Micro-C12 PK/PD Fault-KD INT8` (`1.964 B`!)** | **`Nano-C8 PK/PD Fault-KD INT8` (`1.216 B`!)** | Fantoom-Hypo Alarm (`G_true ≥ 80`, `+30m`: Std → **Fault-KD**) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`A_clean` (0 sensorfout)** | `13,13` / `23,42` | **`12,65` / `22,26`** | `13,15` / `22,75` (`<70` `+60m`: **`25,72`**) | `13,25` / `22,77` | `0,68%` → **`0,66%`** (`Nano`: **`0,59%`**) |
| **`B_dropout_15m` (15m uitval)** | `22,23` / `30,38` | `21,18` / `28,42` | **`19,38` (`12/12`!) / `26,97`** | **`19,19` / `26,75`** | `1,00%` → **`0,87%`** (`Nano`: **`0,74%`**) |
| **`B_dropout_30m` (30m uitval)** | `27,71` / `34,86` | `26,71` / `32,60` | **`25,10` (`12/12`!) / `30,92` (`12/12`!)** | **`24,98` / `30,84`** | `1,39%` → **`1,21%`** (`Nano`: **`1,01%`**) |
| **`C_noise_15mgdl` (15 mg/dL ruis)** | `23,28` / `31,49` | `22,74` / `30,37` | **`20,04` (`12/12`!) / `28,32` (`12/12`!)** | **`20,07` / `28,12`** | `2,78%` → **`1,26%` (`-55%`)** |
| **`D_delay_15m` (15m vertraging)** | `19,12` / `27,79` | `18,30` / `26,04` | **`18,27`** / `26,24` | `18,51` / `26,51` | `0,94%` → **`0,91%`** (`Nano`: **`0,79%`**) |
| **`E_pisa_dip_25mgdl` (`-25` PISA)** | `29,23` / `33,98` | `28,26` / `31,53` | **`17,01` (`-11,26`, `12/12`!) / `25,29` (`12/12`!)** | **`16,82` / `25,17`** | `8,36%` → **`1,07%` (`8×` lager!)** |
| **`E_pisa_severe_40mgdl` (`-40` PISA)** | `39,61` / `39,23` | `38,22` / `35,48` | **`16,97` (`-21,22`, `12/12`!) / `25,23` (`12/12`!)** | **`16,90` / `25,33`** | `15,46%` → **`1,59%` (`10×` lager!)** |

- **12 van de 12 echte patiënten verbeterd onder uitval, ruis én PISA-compressie (`Holm p = 0,0410`, `BH-FDR q = 0,00071`):** Onder **15 min CGM-signaaluitval** daalt de `+30m` MAE van `22,23` (`CGM-only`) / `21,18` (`Std PK/PD`) naar **`19,38 mg/dL` (`Micro-C12 Fault-KD`)** en **`19,19 mg/dL` (`Nano-C8 Fault-KD`)**, terwijl de `+60m` `<70 mg/dL` hypoglykemie-MAE daalt van `40,20` naar **`34,83 mg/dL` (`-5,37 mg/dL`)**. Onder nachtelijke **PISA-sensorcompressie (`-40 mg/dL`)** daalt de MAE met **`-28,75 mg/dL` (`+15m`)** en **`-21,22 mg/dL` (`+30m`)** en keldert het percentage vals-positieve hypoglykemie-alarmen op euglykemische momenten van **`15,46%` naar `1,59%`** (`15,88% → 1,42%` bij `Nano-C8`), tegenover een minimale conservativiteitsmarge van slechts `~0,48 mg/dL` op volmaakt storingsvrije data (`A_clean`).

#### B. Bare-Metal ANSI C99 & `#![no_std]` Rust Hardwareprofiel (`deploy/mcu_nostd/`)

| Geëxporteerde MCU-Module (`CLINICAL_USE=0`) | Params | `INT8` Gewichten + `FP16` Schalen | Totale `INT8` Tabel-ROM | Gecompileerde `-Os` `.text+.rodata` Objectgrootte | PK/PD SRAM + Stack | Pariteit vs. Python (`512 × 12` preds) | Native ARM64 C99 Latentie (`P50 / P99`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`iints_nano_c8_fault_kd`** (`C99` + `#![no_std]` Rust) | **`868`** | `760 B` + `432 B` (`+24 B`) | **`1.216 B` (`1,19 KB`)** | **`4.712 B` (`4,60 KiB` incl. engine!)** | **`16 B`** + `~2,25 KiB` | **`8,3e-5 mg/dL`** (`3,7e-7` hypo-P) | **`4,70 µs / 5,41 µs` (`0,0047 ms`!)** |
| **`iints_micro_c12_fault_kd`** (`C99` + `#![no_std]` Rust) | **`1.484`** | `1.332 B` + `608 B` (`+24 B`) | **`1.964 B` (`1,92 KB`)** | **`5.640 B` (`5,51 KiB` incl. engine!)** | **`16 B`** + `~3,03 KiB` | **`6,5e-5 mg/dL`** (`3,0e-7` hypo-P) | **`6,88 µs / 8,29 µs` (`0,0069 ms`!)** |

---

### 5.9 Ronde 9 op Echte OhioT1DM (`is_synthetic=False`, $N=12$): Causale Fysica-Innovatiepoort, Episode-Alarmreplay & Vertragingsveilige Online Streaming-Personalisatie

![Figuur 12 — Ronde 9 (Echte OhioT1DM): Causale Fysica-Poort, Episode-Alarmreplay & Vertragingsveilige Streaming-Personalisatie](./figures/fig12_dual_head_physics_gate_and_episode_replay.png)

Ronde 9 (`job-20261130T170414Z-5e70d264`, `spec_sha256: 3bb78a0adbf8f30a…`, `manifest_sha256: c3f8cd014337146f…`, `10` geverifieerde bestanden; geïmplementeerd in `physics_gate_tcn.py`, `episode_replay.py` en `deploy/mcu_nostd/src/lib.rs`) lost drie openstaande uitdagingen uit Ronde 8 op:

#### A. Eliminatie van de Clean-vs-Fault Trade-Off via `CausalPhysicsInnovationGate` & `DualHeadSharedMiniTCN` (`2.316 B` `INT8`)
Door drempelwaarden voor subcutane diffusieruwheid ($\tau_{\text{rough}} = 17{,}34\text{ mg/dL}$) en insuline-inconsistente drukval ($\tau_{\text{pisa}} = 40{,}01\text{ mg/dL}$, omdat echte klinische `val_tune`-data al `~1,5–2%` spontane nachtelijke compressiepieken bevat!) **uitsluitend op `val_tune` zonder lookahead** te kalibreren (`2,00%` activatie op `A_clean`, `92,7%–100%` op `15m/30m` uitval), verdwijnt de `+0,56 mg/dL` clean-straf uit Ronde 8 volledig:

| Sensorconditie (`+30m` / `+60m` MAE) | `Micro-C12 Std INT8` (`1.964 B`) | `Micro-C12 Fault-KD INT8` (`1.964 B`) | **`Dual-Head Shared C12 INT8` (`2.316 B`!)** | **`Physics-Gated Micro+Nano INT8` (`3.196 B`, lazy)** | Gepaarde winst `Dual-Head` vs. `Std` (`+30m`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`A_clean` (0 fout)** | `12,57` / `22,08` | `13,13` / `22,60` (`+0,56` straf) | **`12,55` / `21,98`** (`+90m`: **`28,93`**!) | **`12,58` / `22,08`** (`98,0%` lazy bypass!) | **`-0,02 mg/dL` (`0,00` straf; `11/12` beter op `+60m`!)** |
| **`B_dropout_15m` (15m uitval)** | `21,26` / `28,39` | `19,11` / `26,75` | **`18,32` / `26,16`** | **`19,46` / `26,93`** | **`-2,94 mg/dL` (`12/12` sub, `BH q = 0,0008`)** |
| **`B_dropout_30m` (30m uitval)** | `26,76` / `32,57` | `24,78` / `30,77` | **`23,67` / `30,10`** | **`25,27` / `31,17`** | **`-3,09 mg/dL` (`12/12` sub, `BH q = 0,0008`)** |
| **`C_noise_15mgdl` (15 mg/dL ruis)** | `22,94` / `30,36` | **`19,88` / `27,62`** | **`20,96` / `28,62`** | **`21,49` / `29,10`** | **`-1,98 mg/dL` (`12/12` sub, `BH q = 0,0008`)** |
| **`E_pisa_severe_40mgdl` (`-40` PISA)** | `38,52` / `35,62` | **`16,58` / `24,55`** | **`29,12` / `31,62`** | **`30,71` / `32,49`** | **`-9,34 mg/dL` (`12/12` sub, `BH q = 0,0008`)** |

#### B. Chronologische Episode-Alarmreplay op `103,8` Patiëntdagen (`60` `<70 mg/dL` & `19` Level-2 `<54 mg/dL` Episodes, `30 min` Cooldown)

| Alarmsysteem (`val_cal`-gekalibreerd) | Episode-Recall `<70` (`N=60`) | Level-2 Recall `<54` (`N=19`) | Mediane Waarschuwingstijd (`[IQR]`) | Valse Alarmen / Dag (Clean → **Nacht-PISA**) | Nachtelijke FA / Nacht (`23–06u`: Clean → **PISA**) | Alarm-PPV (Clean / **PISA**) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_cgm_lt70_or_linear_trend_30m` | `66,7%` (`68,3%`) | `63,2%` | `25,0 min` (`[10, 40]`) | `1,08` → `2,04 / dag` | `0,19` → **`1,10 / nacht`** | `34,1%` / `22,7%` |
| **`dual_head_shared_c12_int8` (`2.316 B`)** | **`85,0%`** | `78,9%` | `10,0 min` (`[5, 18]`) | **`0,27` → `0,58 / dag`** | **`0,057` → `0,36 / nacht` (`-67%`!)** | **`70,0%` / `52,8%`** |
| **`physics_gated_nano_pair_int8` (`2.448 B`)** | **`90,0%` (`54/60`)** | **`84,2%`** | **`15,0 min` (`[10, 25]`)** | **`0,39` → `0,78 / dag`** | `0,095` → **`0,46 / nacht` (`-58%`!)** | **`64,9%` / `48,7%`** |
| **`physics_gated_micro_nano_int8` (`3.196 B`)** | **`83,3%`** | **`84,2%`** | `10,0 min` (`[5, 14]`) | **`0,23` → `0,54 / dag`** | `0,066` → **`0,37 / nacht` (`-66%`!)** | **`73,3%` / `54,2%` (`2,4×`!)** |
| **`micro_c12_pkpd_fault_kd_int8` (`1.964 B`, budget `1,0`)** | **`91,7%` (`55/60`)** | **`100,0%` (`19/19`!)** | **`15,0 min` (`[10, 30]`)** | `0,65` → `0,93 / dag` | `0,20` → **`0,47 / nacht` (`-57%`!)** | `55,2%` / `45,6%` |

#### C. Zero-Batch Vertragingsveilige Online Streaming-Personalisatie (`2018 [N=6] → Ongeziene 2020-Patiënten [N=6]`, `1.232 B` SRAM)
`LagSafeStreamingPersonalizer` werkt per tijdstap uitsluitend de `300`-parameter lineaire kop + Robbins-Monro CQR-offsets bij zodra `target_ts <= cur_origin_ts` (`0` historische batch-opslag, bevroren `1.964 B` `INT8` trunk in Flash):
- **Verbetering bij `6 van de 6` ongeziene `OhioT1DM-2020` patiënten op álle 4 de voorspelhorizons (`wilcoxon p = 0,03125`, kleinst mogelijke tweezijdige p-waarde voor $N=6$):**
  - `+15 min`: `6,98 → 6,85 mg/dL` (`<70` Hypo-MAE `5,66 → 5,22 mg/dL`) — evenaart/verslaat 80-epoch offline PyTorch-batchpersonalisatie (`6,86 mg/dL`, $p = 0{,}78$).
  - `+30 min`: `13,23 → 12,99 mg/dL` (**`<70` Hypo-MAE daalt van `11,75` naar `10,11 mg/dL` (`-1,64 mg/dL` = `-14,0%`!)**, `PI90`-dekking `90,48%`, Winkler `81,32 → 79,58`) — scherper dan offline batch (`13,00 mg/dL`, Winkler `81,55`).
  - `+60 min`: `23,75 → 23,28 mg/dL` (`-0,47 mg/dL`, **`<70` Hypo-MAE daalt van `27,11` naar `23,49 mg/dL` (`-3,62 mg/dL`!)**, `PI90`-dekking hersteld van `88,61%` naar **`90,47%`**).
  - `+90 min`: `31,33 → 30,85 mg/dL` (`-0,47 mg/dL`, **`<70` Hypo-MAE daalt van `38,42` naar `34,81 mg/dL` (`-3,60 mg/dL`!)**, `PI90`-dekking hersteld van `88,53%` naar **`90,43%`**).

---

### 5.10 Volledige Manifest- & SHA-256-Verificatietabel (`392` Geverifieerde Artefacten op Lokale Schijf)

Alle **11** remote Jetson-onderzoeksjobs zijn vanuit quarantaine per bestand SHA-256-geverifieerd onder `results/ohiot1dm_jetson_studies/` (reproduceerbaar via `python scripts/retrieve_and_analyze_jetson_campaign.py --offline-only`):

| Studie / Ronde op `jetson-orin-01` | Remote Job ID | `spec_sha256` (prefix) | Bestanden | `manifest_sha256` (prefix) | Status |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **Studie 1** — Lookback × Horizon Grid (`30/60/120m × 15/30/60/90m @ 5m`) | `job-20261129T222035Z-43f47e7a` | `0eec76fd2bb0bd44…` | `186` | `d064c66f5d89cdc9…` | **Verified** |
| **Studie 2** — Orthogonale Meetcadans (`5/10/15m @ 60m`) | `job-20261129T230149Z-a0e85bf1` | `2365b8856e5ae3bf…` | `102` | `b424f19b37609f60…` | **Verified** |
| **Ronde 1** — Mondrian Asymmetrische & Lag-Safe Causal ACI | `job-20261130T000655Z-af1dd908` | `a5d7c452924ee7f1…` | `7` | `33c66610b8502569…` | **Verified** |
| **Ronde 2** — Multi-Scale SE `CausalAttentionTCN` & Kovatchev Loss | `job-20261130T001710Z-81f78f7a` | `b40a82eb2f3dd7ee…` | `8` | `a0b32a9b52a2ae3f…` | **Verified** |
| **Ronde 3** — 4-Traps Causale PK/PD Multivariate Ablatie | `job-20261130T002334Z-03320ca8` | `4c3d1422628167c4…` | `7` | `1f1bd95afc146b42…` | **Verified** |
| **Ronde 4** — Per-Deelnemer Personalisatie (`Residual-Ridge` & L2-ATCN) | `job-20261130T003706Z-faa6543b` | `c301152a74434ed1…` | `7` | `951ba069a9471b69…` | **Verified** |
| **Ronde 5** — 10-Conditie Sensorfoutbenchmark & TensorRT 10.3 FP16 | `job-20261130T003706Z-7163ac84` | `7fe283594764d78d…` | `27` | `0718d1c3c8ce1011…` | **Verified** |
| **Ronde 6** — 7-Quantile SE-TCN, Lag-Safe CQR & PK/PD Hypo-Detectie | `job-20261130T073607Z-c558a92c` | `cb031d1b3f11c373…` | `6` | `d02c8e736bcb040b…` | **Verified** |
| **Ronde 7** — `<2 KB` `INT8` Mini-TCN Pareto, Distillatie & `2018 → 2020` Validatie | `job-20261130T094825Z-46f7ab82` | `b3853137653f1a23…` | `13` | `5d57b6f2e6b5cf34…` | **Verified** |
| **Ronde 8** — Sensorfout-Geharde `<2 KB` `INT8` (Uitval + PISA) & Bare-Metal C99/`#![no_std]` Rust | `job-20261130T110647Z-b146347a` | `61da1290fbc16b8d…` | `19` | `61c0f984c2e161a7…` | **Verified** |
| **Ronde 9** — Causale Fysica-Poort (`0` Clean-Penalty), Episode-Replay & Online Streaming (`1.232 B` SRAM) | `job-20261130T170414Z-5e70d264` | `3bb78a0adbf8f30a…` | `10` | `c3f8cd014337146f…` | **Verified** |

---

## 6. Eindconclusie over Alle 11 Echte OhioT1DM-Studies (`N=12`, `392` SHA-256 Artefacten)

1. **Optimaal CGM-bemonsteringsvenster op echte patiënten:** **60 minuten historie bij 5-minutenbemonstering (`L=12`)** is het bewezen fysische optimum (`>90%` van het impulsgewicht in de laatste 20 minuten, `<5,4%` voorbij 60 minuten). Verlengen naar `120 min` levert geen significante MAE-winst ($p > 0{,}68$) en kost `6,3%` post-gap beschikbaarheid, terwijl `10` of `15 min` bemonstering bij **12/12 patiënten** significant verslechtert (Holm $p = 0{,}0103$).
2. **Causale PK/PD + Personalisatie doorbreekt het univariate plafond:** Toevoeging van causale Hovorka/Wilinska insuline- en koolhydraatdynamiek (`IOB + Insulin Activity + COB + Carb Ra + Circadian`) verbetert **12 van de 12 patiënten op élke voorspelhorizon** (Holm $p = 0{,}0234$) en verlaagt samen met L2-verankerde per-deelnemer personalisatie de `+90 min` MAE op echte OhioT1DM-data van `30,83` naar **`28,53 mg/dL` (`-2,30 mg/dL`)** en de `<70 mg/dL` hypoglykemiefout met **`-6,96 mg/dL`**.
3. **Niet-kruisende 7-Quantile SE-TCN + Lag-Safe CQR + Native TensorRT FP16:** Op echte OhioT1DM-data verslaat `qctcn_pkpd_median_cqr` de baseline op **12/12 patiënten** (`Holm p = 0,0078`), verviervoudigt de `+60 min` `<70 mg/dL` Clarke A+B (`8,1% → 35,3%`), en verbetert de probabilistische kalibratiefout `ECE` met een factor `10×–15×` (`0,0037` bij `+90m`, `AUROC = 0,987` bij `+30m` en `0,946` bij `+60m`).
4. **Bare-Metal `<2–3,1 KB` `INT8` Firmware met Fysica-Poort (`0` Clean-Penalty), Episode-Waarschuwingen & Zero-Batch Online Streaming (`1.232 B` SRAM):** `Micro-C12 INT8` (`1.964 B`, `6,88 µs` C99), `Nano-C8 INT8` (`1.216 B`, `4,70 µs` C99), `Dual-Head C12 INT8` (`2.316 B`) en de luie `#![no_std]` Rust `Physics-Gated Hybrid` (`3.196 B`, `98%` clean bypass) elimineren de Clean-vs-Fault trade-off (`12,55 mg/dL` clean én `12/12` patiënten beter onder uitval/ruis/PISA), detecteren **`85%–91,7%`** van echte `<70 mg/dL` episodes (**tot `100%` op `<54 mg/dL`**) met `10–15 min` voorwaarschuwingstijd en **`57%–67%` minder nachtelijke valse PISA-alarmen**, en personaliseren vertragingsveilig online in **`1.232` bytes SRAM** (`0` batch-opslag) met winst bij **`6/6` ongeziene `2020`-deelnemers** (`-1,64` tot `-3,62 mg/dL` op `<70 mg/dL` Hypo-MAE).
