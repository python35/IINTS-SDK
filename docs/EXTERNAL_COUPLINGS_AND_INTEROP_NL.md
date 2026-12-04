# Externe Diabetes-Simulatoren & Open-Source AID-Koppelingen (`iints.interop`)

> **Onderzoeks- en veiligheidsgrens (`clinical_use = False`, `medical_device = False`):**
> Alle koppelingen in `iints.interop` zijn uitsluitend ontworpen voor pre-klinisch *in-silico*-onderzoek, algoritme-auditing en onderwijs. Geen enkel onderdeel mag worden aangesloten op een fysieke insulinepomp of worden gebruikt voor medische besluitvorming. Hoewel de commerciële 2008 UVA/Padova-simulator door de FDA werd aanvaard voor specifieke pre-klinische contexten, erven noch het open-source pakket `simglucose` noch `IINTS-AF SDK` enige klinische of regulatoire goedkeuring.

---

## 1. Architectuur van de Vijf Standaardkoppelingen

Het pakket [`src/iints/interop/`](../src/iints/interop/__init__.py) verbindt de kern van `IINTS-AF SDK` — inclusief het bevroren **`3.196 B` Generation `v2` INT8**-voorspellingsmodel (`Micro-C12 Std INT8` + `Nano-C8 Fault-KD INT8` + `16 B` causale TDD-scaler + fout-gequarantineerde online head/CQR-adapter) — rechtstreeks met vijf gangbare open-source diabetes- en regeltechnische ecosystemen:

1. **UVA/Padova (`simglucose` Dalla Man 2008, `N = 30` populatie) — [`simglucose_bridge.py`](../src/iints/interop/simglucose_bridge.py)**
   - Ontsluit alle 30 niet-lineaire 13-toestands Dalla Man virtuele patiënten (`child#001..#010`, `adolescent#001..#010`, `adult#001..#010`) op exact fysiologisch basaal evenwicht ($u_{\mathrm{basal}} = u_{2ss}\cdot \mathrm{BW}/100\;\mathrm{E/u}$, drift $< 0{,}05\;\mathrm{mg/dL}$ per 5 min) met gepubliceerde `Quest.csv`-ratio's (`CR`, `CF`, `TDI`, `Age`, `BW`, `Gb`).
   - Bevat een geïsoleerde Python 3.12+/3.14-compatibiliteitslader in [`patient_factory.py`](../src/iints/core/patient/patient_factory.py) zodat verouderde upstream imports (`gym.envs.registration` en `pkg_resources`) geen fouten veroorzaken.
2. **OpenAPS `oref0`/`oref1` / AndroidAPS / Trio JSON Wire-Protocol — [`openaps_oref.py`](../src/iints/interop/openaps_oref.py)**
   - Verwerkt standaard OpenAPS JSON-bestanden (`glucose.json`, `profile.json`, `iob.json`, `meal.json`, `currenttemp.json`) naar een volledig schema-compatibel `enact/suggested.json` (`temp`, `bg`, `tick`, `eventualBG`, `minGuardBG`, `insulinReq`, `rate`, `duration`, `units`, `predBGs`: `IOB`, `COB`, `UAM`, `ZT`).
   - Voegt bij `--v2-guard` causale `IINTS v2`-curven (`predBGs.IINTS_V2`, `predBGs.IINTS_PI90_LO`, `iints_v2_guard`) toe met drie fysica-geankerde veiligheidsmechanismen:
     - **Guard A (Actieve PISA-compressie)**: voorkomt onnodige basaal-uithongering wanneer `gate >= 0.25`, `Nano-C8` opwaarts herstel voorspelt en `hypo_prob_30m < 0.30` (zonder ooit een SMB toe te dienen tijdens een sensorfout).
     - **Guard B (Post-PISA Rebound `UAM`-quarantaine)**: onderschept valse *Unannounced Meal* (`UAM`) Super Micro Bolussen (`SMB`'s) gedurende een causaal venster van 35 minuten na drukontlasting van de sensor (`COB < 1 g`), terwijl echte onaangekondigde maaltijden (zonder voorafgaande PISA-klif) hun `UAM`-SMB behouden.
     - **Guard C (`PI90` Hypo-rem)**: dempt tijdelijke basaalafgifte op schone sensordata zodra de 30-minuten `PI90`-ondergrens of `hypo_prob_30m >= 0.35` dreigende hypoglykemie aangeeft.
3. **Nightscout & `CGMSim` v1–v3 JSON-adapter — [`nightscout_cgmsim.py`](../src/iints/interop/nightscout_cgmsim.py)**
   - Bidirectionele conversie zonder externe afhankelijkheden tussen `entries.json` + `treatments.json`, 5-minuten `IINTS`-DataFrames en OpenAPS `oref1`-invoer.
4. **Farama `Gymnasium` Closed-Loop Omgeving — [`gym_env.py`](../src/iints/interop/gym_env.py)**
   - Volledig `gymnasium.utils.env_checker.check_env`-conforme `IINTSClosedLoopGymEnv` over `simglucose`, `hovorka` en `bergman`, voorzien van asymmetrische Magni (2007) glykemische risicobeloning en 8-dimensionale `v2`-toestandsvectoren.
5. **Causale `ReplayBG`-Stijl Klinische Digital-Twin Replay — [`replay_twin.py`](../src/iints/interop/replay_twin.py)**
   - Strikte temporele scheiding (`t < t_split` kalibratie via `DigitalTwinCalibrator` vs. ongeziene `t >= t_split` testdag, `zero_leakage_verified = True`) gekoppeld aan 19-toestands niet-lineaire Hovorka netto-effectsuperpositie met exacte historische identiteit ($\mathrm{RMSE} = 0{,}000000\;\mathrm{mg/dL}$ bij ongewijzigde insuline).

---

## 2. CLI-, Research Studio- en Tauri-integratie

```bash
# Overzicht van alle actieve externe koppelingen
iints interop list-couplings --json

# Inspecteer de 30 UVA/Padova-patiënten (kinderen, adolescenten, volwassenen)
iints interop uva-padova-cohort --age-group child

# Draai OpenAPS oref1 determine-basal met 3.196 B IINTS v2 veiligheidsguard
iints interop oref-enact --glucose glucose.json --profile profile.json --v2-guard --output suggested.json

# Converteer Nightscout / CGMSim exports naar standaard 5-min IINTS CSV
iints interop nightscout-convert --entries entries.json --treatments treatments.json --output-csv run.csv

# Gymnasium RL/control rooktest op UVA/Padova
iints interop gym-smoke --backend simglucose --patient-id adult#001 --steps 24

# Causale klinische ReplayTwin op een eigen 5-min CSV
iints interop replay-twin --csv clinical_day.csv --split-fraction 0.7 --v2-mode risk_aware

# Rechtstreeks vanuit de hoofd-CLI simuleren op een specifieke UVA/Padova-patiënt
iints run --patient-model simglucose --patient-id child#003 --predictor v2_risk_aware_int8
```

Dezelfde functionaliteit is beschikbaar in:
- **FastAPI `Research Studio`** ([`src/iints/studio/app.py`](../src/iints/studio/app.py)): `GET /api/interop/status`, `GET /api/interop/uva-padova-patients`, `POST /api/interop/oref-enact`.
- **`Tauri` Desktop Bridge** ([`src/iints_desktop/tauri_bridge.py`](../src/iints_desktop/tauri_bridge.py)): `interop-status`, `interop-uva-padova-patients`, `interop-oref-enact`.

---

## 3. Samenvatting van de Vooraf Geregistreerde Validatiestudie

Protocol [`preregistered_protocol.json`](../results/external_couplings_and_uva_padova_validation/preregistered_protocol.json) (SHA-256 `43e89aa43cc88991...`, bevroren `v2`-gewichten SHA-256 `6797a6b4f1384584...`):

- **Arm 1A (`N = 30` UVA/Padova voorspellingsoverdracht)**: `+30m` MAE daalt van `31,69 -> 13,12 mg/dL` ($p = 1{,}86\times 10^{-9}$) en tijdens `-38 mg/dL` nachtelijke PISA-compressie van `46,85 -> 22,52 mg/dL` ($p = 1{,}86\times 10^{-9}$). Op het pediatrische cohort (`child#001..#010`, gemiddeld TDI `22,84 E/d`) klemde de `16 B` TDD-scaler zoals vooraf voorspeld op de ondergrens `rho = 1,0000`, wat een transparante OOD-afwijking verklaart (`MAE 14,52 mg/dL`, `PI90 93,95%` t.o.v. `12,85 mg/dL` en `96,61%` bij volwassenen).
- **Arm 1B & Arm 2 (`N = 30` UVA/Padova closed-loop & UAM-discriminatie)**: Koppeling van `IINTS v2` aan OpenAPS `oref1` verlaagt valse post-PISA rebound `UAM`-SMB's met **`-63,8%`** (`1,378 -> 0,499 E`, $p = 2{,}00\times 10^{-4}$) met behoud van `92,7%` van echte onaangekondigde snack-SMB's (`2,624 -> 2,432 E`). Bij `ResearchMealMPC` verbetert `GRI` significant (`21,25 -> 21,02`, $p_{\mathrm{Holm}} = 0{,}00218$). Bij de `Tandem Control-IQ`-emulator daalt het aantal valse PISA-stops met `-25,1%` (`6,10 -> 4,57`, $p = 3{,}52\times 10^{-4}$) en daalt `TBR < 70%` (`2,55% -> 2,22%`), maar verschuift `TIR` met `-2,04%` naar milde hyperglykemie doordat de conservatieve `risk_aware`-ondergrens Control-IQ's `PHGS` afremt.
- **Arm 3 (`N = 36` echte klinische patiënten: `12 AZT1D` + `12 HUPA-UCM` + `12 ShanghaiT1DM`)**: Op ongeziene 24-uurs testdagen verlaagt `OpenAPS oref1 + IINTS v2 Guard` significant zowel `TBR < 70 mg/dL` (`16,67% -> 14,95%`, $\Delta = -1{,}72\%$, $p = 1{,}36\times 10^{-4}$), valse PISA-stops (`2,39 -> 2,08`, $p = 0{,}0171$) als de samengestelde `GRI` (`65,02 -> 61,54`, $\Delta = -3{,}47$, $p_{\mathrm{Holm}} = 0{,}0245$), terwijl `TIR` stijgt van `59,18% -> 60,19%`.
