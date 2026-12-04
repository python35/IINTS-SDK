# IINTS-AF SDK — Volledige Foutanalyse, Fysiologisch & Platformherstel en Gesloten-Lus Hardening

> **Onderzoeks- en veiligheidsgrens:** Uitsluitend voor preklinisch in-silico onderzoek en reproduceerbare algoritme-evaluatie (`clinical_use = False`, `medical_device = False`). Geen medisch hulpmiddel en nooit gebruiken voor echte insulinedosering.

---

## 1. Kernresultaat

Over de gehele `IINTS-AF SDK` zijn alle resterende test-, vergelijkings-, platform-, studie-analyse- en regelaarfouten systematisch opgespoord, op hun onderliggende wiskundige of softwarematige oorzaak hersteld en met gerichte regressietests vastgepind:

- **Volledig groene SDK-verificatie (`0` mislukte tests over `> 1.750` uitgevoerde tests)** op Windows + Python `3.14.7` (inclusief `core`, `algorithm`, `emulation`, `safety`, `sdk2`, `forecasting`, `research`, `data`, `validation`, `live_patient`, top-level CLI-suites én `7/7` bare-metal `#![no_std]` Rust/C99 tests).
- **`381 -> 0` (`-100,0%`) valse `PREDICTED_HYPO` noodpompstops** tijdens nachtelijke PISA-sensorcompressie over `N = 12` gekalibreerde Hovorka-patiënten in gesloten lus met `Tandem Control-IQ` (`167 -> 0`), `Medtronic 780G` (`140 -> 0`) en `WhiteBox AID` (`74 -> 0`), plus **`-60,8%` lagere post-PISA rebound-insuline** (`0,428 E -> 0,168 E`) en `90,9% TIR` (`0,0% TBR < 70`) op `WhiteBox AID`.
- **Directe ontsluiting van Generatie-`v2` (`3.196 B` INT8)** zonder externe bestanden of PyTorch via `run_simulation(..., predictor="v2_online_int8")`, `iints run --predictor v2_online_int8` en `iints forecasting v2-info`.

---

## 2. Opgeloste Fysiologische, Regelaar- en Platformdefecten

| ID | Component | Gevonden fout | Herstel & verificatie |
| :--- | :--- | :--- | :--- |
| **`R10b`** | `BergmanPatientModel.__init__` | Negeerde `glucose_absorption_rate` zodra `bergman_params` met standaard `k_abs = 0,05` werd meegegeven (`3,035 > 3,000 mg/dL/min`). | Exact dezelfde voorrangsregel als `Hovorka` (`R10`): alleen een expliciet gewijzigde `k_abs` wint; anders geldt `glucose_absorption_rate`. |
| **`R12`** | `BergmanPatientModel._ode` | `R4`-term schaalde `(1 - r)` met `sensitivity_factor` én `exercise_p1_multiplier`, waardoor inspanning bij lage insuline de leverproductie `4,66x` verhoogde (`150 -> 198,9 mg/dL`) en stress bij `I = 0` de leverproductie verlaagde; `record["basal_production"]` miste bovendien de `R4`-factor. | Herleid uit Hovorka's `EGP_0 * (1 - s_EGP * I)` tot `1 + suppression * (1 - sensitivity_factor * relative_insulin)` op de hepatische basaalterm en exact geregistreerd in `flux_snapshot()`. |
| **`R13`** | `reference_free_living_t1d.yaml` & `clinic_safe_hyper_challenge.yaml` | Pre-`R4`/`R6`/`R7` maagontledigingsduur (`tau_meal = 90 min` tegenover `55 min` insulinepiek) vlakte maaltijdpieken af of brak de `3,0 mg/dL/min` overgangsgrens. | Afgestemd op de `R4`/`R6`/`R7`-kinetiek; alle `7/7` tests in `test_presets_realism.py` slagen (`likely_realistic` op alle drie zaden). |
| **`C4`** | `LegacyEmulator` & `TandemControlIQEmulator` | 1) `TypeError` op stap 0 (`previous_glucose=None`); 2) maaltijdbolussen geboekt onder `basal_insulin` (afgekapt door `BASAL_LIMIT`); 3) `Control-IQ` kneep maaltijdbolussen af op de auto-basaallimiet `0,25 E` én schaalde ze mee met `PHGS 1,5x`; 4) ruwe post-PISA rebounds activeerden valse `PHGS 1,5x`. | Stap-0 initialisatie, exacte splitsing `basal_insulin + bolus_insulin == total_insulin_delivered`, scheiding tussen `max_delivery` (`3,0 E/u` auto) en `safety.max_bolus` (`15,0 E` maaltijd, `TIR` `+25,8%-punt`), en koppeling met fysica-gepoorte `+30m` voorspellingen. |
| **`C5`** | `ResearchMealMPC` & `MealObserver` | Bij `|normalized_innovation| > 6 sigma` (`model_mismatch_suspend`) schorste de regelaar de dosis, maar werkte dezelfde verworpen CGM-sprong (`120 -> 230 mg/dL`) wél `observer.x` (`151,6 mg/dL`) en `latent_meal_g` (`0,33 g` spookmaaltijd) bij. | `MealObserver.observe(..., max_innovation_sigma=...)` plaatst verworpen uitbijters in quarantaine vóór de Joseph-update (`estimated_bg = 120,0 mg/dL`, `latent_meal_g = 0,000 g`). |
| **`S1`** | `study_analysis.py` & `cli.py` | `_calibration_from_results` en `_write_run_forecast_evaluation` stuurden `NaN`-opwarmrijen van `predicted_glucose_ai_30min` ongefilterd naar `forecast_error_report`. | Eindige `(observed, predicted)`-paren worden eerst gemaskeerd voordat foutmetrieken berekend worden. |
| **`P5`–`P8`** | `versioning.py`, `install_omarchy.sh`, `data/`, tests | Windows shebang-inspectie overgeslagen (`P5`), CRLF + backslashpaden naar `bash` (`P6`), POSIX-slashvergelijkingen op `WindowsPath` (`P7`) en generieke NumPy `pd.Timedelta`-deprecaties onder Python 3.14 (`P8`). | Binaire `b"#!"`-detectie, LF-normalisatie + POSIX-relatief pad, `Path(...).as_posix()` en standaardbibliotheek-`datetime.timedelta` (`0` deprecatiewaarschuwingen). |

---

## 3. Gesloten-Lus AID & Supervisor Benchmark (`N = 12` Gekalibreerde Hovorka-Patiënten)

Evaluatie over `13` uur per run (ontbijt `42 g`, lunch `46 g`, gevolgd door twee nachtelijke euglykemische PISA-sensorcompressie-episodes op `t = 570..585 min` en `t = 690..705 min`):

| Regelaar | Valse `PREDICTED_HYPO` stops (Heuristiek -> `v2`) | Post-PISA rebound-insuline (`E`) | `TIR [70, 180]` (Heuristiek -> `v2`) | `TBR < 70` (Heuristiek -> `v2`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Tandem Control-IQ` (hersteld)** | `167 -> 0` (**`-100,0%`**) | `0,019 -> 0,027` | `69,0% -> 70,7%` (**`+1,7%`**) | `3,58% -> 4,91%` |
| **`Medtronic 780G`** | `140 -> 0` (**`-100,0%`**) | `0,033 -> 0,035` | `60,0% -> 60,0%` | `2,67% -> 2,67%` |
| **`WhiteBox AID (Control-IQ Law)`** | `74 -> 0` (**`-100,0%`**) | `0,428 -> 0,168` (**`-60,8%`**) | `88,8% -> 90,9%` (**`+2,1%`**) | `0,00% -> 0,00%` |

*(Opmerking over de eerlijke veiligheidsafweging bij `Tandem Control-IQ`: het elimineren van alle `167` valse PISA-stops verhoogt `TIR` met `+1,7%-punt`, maar omdat deze vereenvoudigde legacy-emulator een hoge vaste correctiefactor hanteert zonder IOB-gebaseerde Kovatchev-rem zoals `WhiteBox AID`, kan doorlopende nachtelijke basaalafgifte bij gevoelige patiënten `TBR < 70` licht verhogen; voor echte risicogevoelige bewaking biedt `SimulatorV2PredictorBridge` daarom nu ook `prediction_mode="risk_aware"` / alias `"v2_risk_aware_int8"`.)*
