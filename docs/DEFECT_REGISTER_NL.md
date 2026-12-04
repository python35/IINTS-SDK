# Defectregister

> Status van de niet-behaalde criteria uit *IINTS-AF Wetenschappelijke toetsing*
> (12 oktober 2026, git 7f5929c1) plus de bevindingen uit de daaropvolgende
> fysiologische realisme-benchmark. Werk dit bij bij elke release: elk defect
> heeft een status, een oorzaak, een oplossing en een test die hem vastpint.
>
> Onderzoek en onderwijs. Geen klinische validatie.

## Samenvatting

| | Aantal |
|---|---|
| Niet-behaalde criteria in de audit | 15 |
| Opgelost en vastgepind met een test | 14 |
| Open (modelbeperking, gedocumenteerd) | 1 |
| Open (bron- en herkomstbeperking) | 1 |
| Bevindingen in de graftlaag, opgelost en vastgepind | 7 |
| Open punten in de graftlaag (bron of meting nodig) | 5, nu alle vijf afdwingbaar gemeld in code |
| Gedragsbanden van de patiëntlaag, afgedwongen per backend | 8 |
| Open bevindingen in de regellaag (C1-C3) | 3 |

## Opgelost

| ID | Criterium uit de audit | Voor | Na | Oorzaak en oplossing | Test |
|---|---|---|---|---|---|
| D1 | `timeline/bergman same_row_glucose_snapshot` | 1.638 mg/dL | 0.000 | De compartimentkolommen werden ná de stap gelezen en `glucose_actual_mgdl` ervóór. Alle toestandskolommen worden nu op het tijdstip van de rij vastgelegd; `interval_end_minutes` benoemt het interval expliciet en `patient_iob_units_interval_end` geeft de eindtoestand apart. | `test_d1_one_row_describes_one_instant_bergman` |
| D1 | `timeline/hovorka same_row_glucose_snapshot` | 4.888 mg/dL | 0.000 | idem | `test_d1_one_row_describes_one_instant_hovorka` |
| D1 | `timeline/advanced same_row_glucose_snapshot` | 2.186 mg/dL | 0.000 | idem | `verify_contracts.py` (D1, advanced) |
| D2 | `timeline/bergman exact_duration_integration` | 125 min | 120 min | De lus liep `while current_time <= duration_minutes` en voerde een extra interval uit. De lus stopt nu vóór het eindpunt, een niet-deelbaar laatste interval wordt ingekort, en `endpoint_observation()` levert de eindtoestand los van de intervalafgifte. | `test_d2_run_integrates_exactly_the_requested_horizon` |
| D2 | `timeline/hovorka exact_duration_integration` | 125 min | 120 min | idem | idem (geparametriseerd) |
| D2 | `timeline/advanced exact_duration_integration` | 125 min | 120 min | idem | idem |
| D3 | `controller/pid pid_sample_period` | factor 11.72 | 2.3e-14 % | De integraal groeide per aanroep en de afgeleide was een kaal verschil, dus de gains hingen aan de sampletijd. Beide termen rekenen nu per referentie-interval van 5 minuten, met trapeziumintegratie. | `test_d3_pid_hourly_dose_is_portable_across_sample_times` |
| D4 | `pump/all cap_and_quantization_compatible` | 5083 / 10.000 | 0 / 10.000 | De afgiftecap werd ná de kwantisatie toegepast en kon de dosis op een halve stap zetten. De effectieve cap wordt nu naar beneden op het stappenraster gelegd. De harde cap wordt nooit overschreden, alleen strenger. | `test_d4_every_delivery_is_a_whole_number_of_steps` |

Hermeten met `verify_contracts.py`; de uitkomsten staan in
`contract_verification.csv`.

### Gedragswijzigingen die hierbij horen

1. **Rijsemantiek.** Een rij beschrijft het halfopen interval
   `[time_minutes, interval_end_minutes)`. Een run van 120 minuten met stap 5
   levert 24 rijen in plaats van 25; de waarneming op t = 120 komt uit
   `endpoint_observation()`. `tests/core/test_safety_config.py::test_sensor_fail_soft_rate_limits_toward_incoming_value`
   vroeg 10 minuten en keek naar de rij op t = 10; die vraagt nu 15 minuten.
2. **PID op 5 minuten.** Door de trapeziumregel levert de PID bij een
   constante fout van 1 mg/dL nu 1.97 E per uur in plaats van 2.03 E, een
   verschil van 3% op het afstempunt. Dat is de prijs voor sampletijd-
   onafhankelijkheid; de gains zelf zijn ongewijzigd.
3. **Pomp.** Met cap 0.975 E en stap 0.05 E is de effectieve cap 0.95 E. Een
   cap die wél een geheel aantal stappen is, verandert niet.

## Waarom R4 op 0.392 staat en niet op 1.0

De geleverde waarde is **afgeleid, niet gefit**. De Hovorka-parameterset
schrijft de productie als `EGP_0 · (1 − x3)` en komt bij basale insuline uit op
x3 = 0.28153, onafhankelijk van de geprogrammeerde basaalstand. Productie
zonder insuline is dus 1/(1 − 0.28153) = 1.392 maal de basale waarde, oftewel
een onderdrukking van 0.392.

Een waarde van 1.0 zou aantrekkelijker ogen. Ze geeft een pompstophelling van
0.570 mg/dL/min, dichter bij het gemiddelde van 0.62 uit de occlusiereview
(bereik 0.36 – 0.81), en ze laat Bergman **alle acht** banden halen in plaats
van zeven. Toch is ze niet gekozen, om twee redenen:

1. **Niets steunt 1.0 behalve de banden zelf.** Een model afstemmen op zijn
   eigen acceptatiecriteria is kalibratie, geen validatie.
2. **De achtste band die erbij komt is juist een waarschuwing.** Bij 1.0 komt
   ook `realised_isf_ratio` binnen bereik, doordat een correctiebolus dan
   bovenop zijn opnamewerking ook de productie fors onderdrukt. Dat één knop
   precies op de waarde die het bandentotaal maximaliseert twee heel
   verschillende banden repareert, is een teken van afstemming, niet van
   fysiologie.

De prijs is dat de geleverde 0.269 mg/dL/min **onder** het gerapporteerde
klinische bereik van 0.36 – 0.81 ligt. Die spanning is echt en blijft open: de
afleiding en de occlusiemeting zijn het niet eens, en de afleiding heeft
voorrang gekregen omdat ze herleidbaar is. Een directe meting van
EGP-onderdrukking bij pompstop zou de knoop doorhakken.

## Open

| ID | Criterium | Waarde | Waarom nog open | Waar gedocumenteerd |
|---|---|---|---|---|
| B1 | `data/all local_metadata_consistency` | 0 | De lokale Ohio-bestanden hebben tegenstrijdige metadata en geen geverifieerde herkomstketen. Dit is een bron- en gebruiksbeperking, geen codefout. Oplossing hoort bij de externe-validatiemijlpaal: geverifieerde originele data met gedocumenteerde eenheden. | auditrapport, paragraaf "Externe bronnen en herkomst" |
| C1 | Afstelling van `PIDController` | 65.44 E in 175 min; glucose 21.5 mg/dL | Op de gekalibreerde Hovorka-patiënt (ISF 50, basaal 0.8 E/u) met een onaangekondigde maaltijd van 60 g geeft de meegeleverde PID zes keer de dagdosis in minder dan drie uur en drijft de glucose buiten het aangegeven domein van het patiëntmodel, zodat de simulatie afbreekt. Gemeten met de dosis uit `predict_insulin` omgerekend naar een debiet over de stap van vijf minuten. Nog niet gerepareerd: de afstelling herzien zou een eigen voor-geregistreerde ronde vragen, en de regelaar wordt in de vergelijkingsopstelling gebruikt. | `REGELTHEORIE_4_BEPERKTE_REGELAAR_NL.md`, paragraaf 6 |
| C2 | `MPCController.prediction_horizon_mins` staat standaard op 60 | ziet 0.4 % van de DC-werking | De traagste pool van het gelineariseerde Hovorka-model is 768 minuten; een horizon van 60 minuten is 0.08 tijdconstante en beslaat 0.4 % van wat een aanhoudend debiet uiteindelijk doet. Een regelaar die het effect van zijn eigen actie niet ziet, blijft doseren. De wiskundig juiste remedie is niet een langere horizon maar een eindkost met de oneindig-horizon Riccati-matrix. Niet toegepast op de bestaande MPC: die werkt op het niet-lineaire Bergman-model, waar de matrix niet rechtstreeks geldt. | `REGELTHEORIE_4_BEPERKTE_REGELAAR_NL.md`, paragraaf 5; `horizon_eis.csv` |
| C3 | Storingsmodel van de afgeleide regelaar | onder 70 mg/dL bij r ≤ 300 | De integrerende storing uit deel 3 veronderstelt een constante storing; een maaltijd is een voorbijgaande puls met een eigen absorptievorm. Dat een hogere insulineprijs de onderschrijding wegneemt (r = 1000: niets onder 70) betekent alleen dat een voorzichtige regelaar minder schade doet met een verkeerd storingsmodel. Oplossing: twee extra toestanden met de maagontledigings- en absorptietijdconstanten in plaats van één integrator. | `REGELTHEORIE_4_BEPERKTE_REGELAAR_NL.md`, paragraaf 7 |

## Bevindingen uit de realisme-benchmark

Deze stonden niet in de oorspronkelijke audit; ze komen uit de fysiologische
toetsing van de patiëntlaag.

| ID | Bevinding | Status |
|---|---|---|
| R1 | De ingestelde ISF werd niet gerealiseerd (1 E gaf 33.9 in plaats van 50 mg/dL op Hovorka; 7.5 op Bergman) | Opgelost voor Hovorka via `from_clinical_targets()`; gemeten 49.5 mg/dL/E. Open voor Bergman/Advanced. |
| R2 | De basaalstand had geen stationair effect (spreiding 0.00 mg/dL over 0.4-1.6 E/u) | Opgelost voor Hovorka (187 mg/dL over 0.5-1.5x de afgeleide stand). Voor Bergman alleen met `insulin_action_reference="plasma_ib"`, en dan nog beperkt (17.8 mg/dL). |
| R3 | Het vastenevenwicht liep weg bij ISF ongelijk aan 50 (71 mg/dL bij ISF 40, 45 bij ISF 60) | Opgelost: gekalibreerde patiënten driften 0.00 mg/dL bij elke ISF. |
| R4 | `Bergman`/`Advanced` trekken glucose terug naar de startwaarde met tijdconstante 1/p1 ≈ 36 min, ook zonder insuline | **Gesloten voor Bergman.** Het minimale model vouwt de leverproductie in de constante `p1 · Gb`, zodat `X → 0` de vergelijking reduceert tot `−p1 · (G − Gb)`: een patiënt zonder insuline keert terug naar Gb in plaats van te stijgen. Er is nu `egp_insulin_suppression`, waarmee plasma-insuline de productie onderdrukt ten opzichte van haar basale waarde; bij `I = Ib` verandert er niets, dus de basale evenwichtstoestand blijft exact. De onderdrukking schaalt mee met dezelfde gevoeligheidsfactor als `p3`, zodat inspanning, stress en dageraadresistentie haar net zo verzwakken (zonder dat kocht extra insuline onder resistentie evenveel verlaging als zonder — gevonden doordat `test_extra_insulin_buys_less_lowering_under_resistance` omviel). Gemeten, acht uur na pompstop: **120 → 135.8 mg/dL** werd **120 → 186.0**, en de helling tussen 1 en 4 uur ging van **0.061 naar 0.269 mg/dL/min**. Bergman gaat daarmee van 5/8 naar **7/8** banden. Terugvalpad: `egp_insulin_suppression=0.0` geeft het gepubliceerde minimale model. Vastgepind met zes tests in `test_patient_balance_and_pk.py`. |
| R5 | `Hovorka` verwierp alleen negatieve glucose en kon 0.0 mg/dL rapporteren | **Gesloten.** De standaard van `min_glucose_mgdl` staat nu op 20.0 mg/dL, gelijk aan de ondergrens die de basisklasse voor de andere patiëntmodellen hanteert (`models.py`, `proposed_glucose < 20.0`). Hovorka was de enige uitzondering. Wie het oude gedrag wil, zet `min_glucose_mgdl=0.0` expliciet. De volledige kernsuite (273 tests) blijft groen. Vastgepind met `test_hovorka_now_refuses_impossible_glucose_by_default` en `test_the_old_floor_is_still_reachable_on_purpose`. |
| R6 | Insuline-PK: plasmapiek 80 min tegen 40-60 min voor aspart | **Gesloten.** De absorptieconstante kwam uit `insulin_peak_time` (standaard 75 min), een *werkings*piekinstelling. De geleverde standaard is nu `DEFAULT_INSULIN_ABSORPTION_TMAX_MINUTES = 55.0`, gelijk aan Hovorka 2004 en binnen de 59.2 ± 14.4 min die Ruan et al. 2014 voor aspart rapporteren. Gemeten plasmapiek: **80.0 → 60.0 min**, binnen de band van 40-90. Dezelfde voorrangsregel als R9/R10: expliciete override wint, dan een expliciet gezette `insulin_peak_time` (geeft 80.0, dus bestaande studies die hem zetten veranderen niet), dan de standaard. Vastgepind met drie tests in `test_patient_balance_and_pk.py`. |
| R7 | Maaglediging Bergman 80 min uit `carb_absorptieduur/3` tegen circa 40 min in de literatuur | **Gesloten.** De geleverde standaard is nu `DEFAULT_GASTRIC_EMPTYING_MINUTES = 40.0`, gelijk aan de eigen `BergmanParameters.tau_meal` en aan Hovorka's `t_max_G`. Gemeten `tau_meal`: **80.0 → 40.0 min**. Een expliciet gezette `carb_absorption_duration_minutes` houdt de oude afleiding (300 min geeft nog steeds 100). |
| R8 | `from_clinical_targets(..., auto_carb_factor=True)` schreef de opgeloste koolhydraatratio niet terug in het kalibratierecord. Het teruggegeven model klopte, maar het gedocumenteerde terugspeelpad — `patient.calibration` bewaren en met `build()` herbouwen — leverde een patiënt met de standaardratio 10 g/E in plaats van de gekalibreerde 18 g/E. Gemeten gevolg: een met de eigen ratio gedekte maaltijd dreef de patiënt naar 61.3 mg/dL en liet hem na zes uur 49.7 mg/dL onder de uitgangswaarde. | Opgelost: de ratio wordt nu in het record opgenomen (`dataclasses.replace`, het record is frozen). Na de reparatie: afwijking +0.85 mg/dL, laagste glucose 120.0. Vastgepind met `test_calibration_replays_the_patient_it_calibrated`. |

| R9 | `HovorkaParameters.t_max_I` werd door de ODE **nooit gelezen**. Het veld bestaat, staat in de documentatie, wordt gevalideerd en wordt bij constructie overgenomen (`patient.params.t_max_I` klopt), maar `_insulin_tmax_minutes()` gaf uitsluitend `t_max_I_override` terug of een vaste tabel op `insulin_type`. Gemeten: de piektijd van plasma-insuline bleef exact 64 minuten bij t_max_I = 25, 35, 55 en 90, en ook `insulin_peak_time` bleek inert. Dit raakt precies de route om een gepubliceerde parameterset te installeren: die zet `t_max_I` en kreeg stilzwijgend 55 minuten. | Opgelost: de volgorde is nu override, dan een expliciet gezette `t_max_I`, dan de insulinetypetabel. Omdat de tabel alleen nog geldt zolang `t_max_I` op zijn standaard staat, verandert geen bestaand gedrag. Na de reparatie geeft t_max_I 25/35/55/90 een plasmapiek op 34/44/64/98 minuten, en fiasp/novolog/regular blijven 44/64/98. Vastgepind met `test_r9_t_max_i_reaches_the_ode`, `test_r9_insulin_type_table_still_applies_at_the_default` en `test_r9_explicit_override_still_wins`. |

| R10 | `glucose_absorption_rate` werd stilzwijgend genegeerd zodra `hovorka_params` werd meegegeven. De constructor koos tussen beide in plaats van ze te combineren, zonder melding. Gemeten: dezelfde configuratie gaf 275.63 mg/dL zonder en 283.55 mg/dL mét een **veldsgewijs identiek** parameterobject, doordat `t_max_G` in het ene geval uit de opnamesnelheid volgde (80 min) en in het andere op zijn standaard bleef (40 min). Gevonden doordat in de herbouwronde de fitfout omhoogging terwijl een coördinaatafdaling vanaf het vorige optimum dat niet kan: één van de vier gefitte parameters bleek inert. | Opgelost met dezelfde voorrangsregel als R9: een expliciet gezette `t_max_G` in het parameterobject wint, anders wordt `glucose_absorption_rate` erop toegepast. Zonder parameterobject verandert er niets. Vastgepind met `test_r10_absorption_rate_survives_a_parameter_object`. |

| R11 | Een gemeten glucose werd in een lopende simulatie geïnjecteerd door `ode_state[0]` (`Q1`) te overschrijven via `set_state`. Het langzame compartiment `Q2` bleef daarbij op zijn oude waarde staan, waardoor de evenwichtsverhouding Q2/Q1 = 0.394 brak en de overgebleven massa via `k_12` terugstroomde: het model kroop na elke herankering terug naar het niveau van vóór de herankering. Gemeten in de AZT1D-vergelijking: een tekenfout in de rustvensters die met de horizon oploopt van +1.5 naar +14.7 mg/dL, en een restruimte tot de haalbare bovengrens die juist in de makkelijkste vensters het grootst was. Dit was een fout in de meetopzet, niet in de modelcode — maar de SDK bood geen veilige manier om het goed te doen. | Opgelost met `HovorkaPatientModel.anchor_glucose(glucose_mgdl)`, die `Q1` zet en `Q2` met dezelfde factor schaalt; `rescale_slow_compartment=False` reproduceert het oude gedrag bewust. Gevolg van de reparatie in de validatie: RMSE op 60 minuten van 40.8 naar 35.8 mg/dL, beter bij tien van de tien personen, en de gefitte `t_max_I` keert terug naar de gepubliceerde 55 minuten. Vastgepind met `test_r11_anchor_glucose_preserves_the_compartment_ratio`, `test_r11_anchor_without_rescaling_drifts_back` en `test_r11_anchor_glucose_rejects_impossible_values`. |

| M1/M2 | Het `Custom`-model had geen glucosebalans: er was geen term die endogene productie tegenover insulineafhankelijke opname zette, dus een geprogrammeerd basaal werkte als een permanente aftreksom. Nuchter bij doel 110 zakte het naar 87.7-89.5 mg/dL, bij doel 150 naar 127.2-129.5, en het haalde **nul van de acht** gedragsbanden. | **Gesloten.** Er is een endogene productieterm bijgekomen die het geprogrammeerde basaal precies balanceert, en de patiënt wordt nu geconstrueerd met de basaalinsuline van het voorafgaande werkingsvenster al aan boord, zodat een nuchtere run in evenwicht begint in plaats van eerst op te lopen. Gemeten, voor → na: nuchtere drift 99.06 → **0.00** mg/dL, laagste glucose 20.94 → **120.00**, pompstop 0.00 → **0.40** mg/dL/min, gehaalde ISF niet meetbaar → **0.86** van de ingestelde, basaalrespons 2.21 → **249.8** mg/dL, maaltijdafwijking na 6 u -99.06 → **0.00**. Daarmee gaat `Custom` van 0/8 naar **7/8**; de achtste band (`plasma_insulin_tmax_minutes`) blijft buiten bereik omdat het model geen plasmacompartiment heeft. `endogenous_production_scale=0.0` reproduceert het oude gedrag bewust. Vastgepind met zes tests in `test_patient_balance_and_pk.py` plus twee in `test_patient_support_thresholds.py`. |
| R10b | `BergmanPatientModel` negeerde net als `Hovorka` (`R10`) stilzwijgend `glucose_absorption_rate` wanneer `bergman_params` met standaard `k_abs=0.05` werd meegegeven (`3.035 > 3.000` mg/dL/min bij 60 g maaltijd). | **Gesloten.** Dezelfde voorrangsregel als `R10` toegepast: een expliciet afwijkende `k_abs` in `bergman_params` wint; anders wordt `glucose_absorption_rate` overgenomen. Vastgepind met `test_meal_bioavailability_limits_absorbed_carbs`. |
| R12 | De `R4`-formule schaalde `(1 - relative_insulin)` met `sensitivity_factor` én vermenigvuldigde de extra hepatische productie met `exercise_p1_multiplier`, waardoor inspanning bij `I < Ib` de leverproductie met factor 4.66 opstuwde (`150 → 198.9` mg/dL) en stress bij `I = 0` de productie verlaagde; daarnaast miste `record["basal_production"]` de `R4`-factor in `flux_snapshot()`. | **Gesloten.** Geformuleerd volgens Hovorka's `EGP_0 · (1 − s_EGP · I)` als `1 + suppression · (1 − sensitivity_factor · relative_insulin)` op de hepatische basaalterm `p1 · stress_p1_multiplier · Gb_eff`, en exact overgenomen in `record["basal_production"]`. Vastgepind met `test_exercise_lowers_glucose`, `test_simulator_applies_physiological_stress_event` en `test_bergman_recorded_fluxes_reconstruct_the_glucose_derivative`. |
| R13 | Referentieprofielen `reference_free_living_t1d.yaml` en `clinic_safe_hyper_challenge.yaml` droegen nog pre-`R4`/`R6`/`R7` maagontledigingsinstellingen (`tau_meal = 90` min tegenover `55` min insuline-absorptie), waardoor maaltijdpieken wegvielen of `hyper_challenge` de `3.0` mg/dL/min domeingrens overschreed. | **Gesloten.** Afgestemd op de `R4`/`R6`/`R7` kinetiek binnen de `3.0` mg/dL/min overgangsgrens; alle presets in `test_presets_realism.py` (`7/7`) slagen zonder domeinbreuk. |
| C4 | `LegacyEmulator.predict_insulin` crashte op stap 0 met `TypeError` (`previous_glucose=None`), boekte maaltijdbolussen volledig onder `basal_insulin` (waardoor `BASAL_LIMIT` maaltijdbolussen afkapte), `TandemControlIQEmulator` begrensde maaltijdbolussen op de auto-basaallimiet `0.25 E` én schaalde ze mee met `PHGS 1.5x`, en post-PISA sensorrebounds activeerden valse `PHGS`-overdosering. | **Gesloten.** Veilige stap-0 initialisatie, exacte splitsing `basal_insulin + bolus_insulin == total_insulin_delivered` inclusief `meal_bolus`, scheiding van `max_delivery` (`3.0 E/u` auto-correctie) en `safety.max_bolus` (`15.0 E` maaltijdbolus) in `Control-IQ`, en integratie van fysica-gepoorte `+30m` voorspellingen (`SimulatorV2PredictorBridge`). Vastgepind in `tests/emulation/test_emulators.py`. |
| C5 | `ResearchMealMPC` schorste afgifte bij `|normalized_innovation| > innovation_limit_sigma` (`model_mismatch_suspend`), maar liet dezelfde verworpen CGM-uitbijter wél `MealObserver.x` en `latent_meal_g` aanpassen. | **Gesloten.** `MealObserver.observe(..., max_innovation_sigma=...)` plaatst verworpen uitbijters in quarantaine vóór de Joseph-toestandsupdate (`innovation_quarantined=True`, `latent_meal_g = 0.0` g). Vastgepind in `tests/algorithm/test_research_meal_mpc.py`. |
| S1 | `study_analysis._calibration_from_results` en `cli._write_run_forecast_evaluation` stuurden ongemaskeerde `NaN`-opwarmrijen door naar `forecast_error_report`, wat faalde met `ValueError: predicted must contain only finite values`. | **Gesloten.** Eindige `(observed, predicted)`-rijen worden eerst gemaskeerd; geverifieerd met `run_simulation(..., predictor="v2_online_int8")` en `tests/test_cli_expo_tools.py`. |

De getallen in R1 tot en met R3 komen uit de oorspronkelijke benchmark. Voor
protocolgebonden waarden is `docs/PATIENT_MODEL_SUPPORT_NL.md` leidend: daar
staat bij elke band welk protocol hem meet, en dezelfde grootheid kan onder een
ander protocol een andere waarde hebben zonder dat een van beide fout is.

## Ondersteuningsregister van de patiëntlaag

Roadmappunt 2 is uitgewerkt in `docs/PATIENT_MODEL_SUPPORT_NL.md`, met het
beleid als data in `iints/core/patient/support.py` en afgedwongen door
`tests/core/test_patient_support_thresholds.py` (20 tests). Acht
gedragsbanden, vijf backends; per backend is elke band óf een eis óf expliciet
buiten scope met reden. De tests controleren beide richtingen: een geëiste
band moet gehaald worden, en een claim van "buiten scope" moet nog waar zijn —
anders faalt de release omdat het register is verouderd.

Uitkomst: alleen `HovorkaPatientModel.from_clinical_targets(...)` haalt alle
acht banden (8/8). Daarna `advanced` (7/8), `hovorka` (6/8), `bergman` (5/8) en
`custom` (0/8). De standaard van `PatientFactory` blijft Bergman voor software-
en controllerwerk; voor fysiologische uitspraken is de gekalibreerde Hovorka de
standaard. Het omzetten van het alias `auto` staat als voorstel genoteerd, niet
als doorgevoerde wijziging.

## Nazorg bij M1/M2: een test die het defect vastlegde

`tests/core/test_safety_config.py::test_simulator_keeps_raw_and_sensor_validation_history_separate`
eiste dat de werkelijke glucose exact 120.0 mg/dL bleef bij een afgifte van
0.0 E. Dat hield alleen omdat het `Custom`-model geen endogene productie had:
een patiënt die **helemaal geen insuline kreeg** bewoog niet. Sinds M1/M2 stijgt
hij, langzaam — over 20 minuten 0.05 mg/dL, en bij een echte pompstop 0.40
mg/dL/min. De test toetst de scheiding tussen ruwe en sensorgeschiedenis, niet
de fysiologie, en begrenst de drift nu op minder dan 1 mg/dL: ruim onder alles
wat sensorruis met een spreiding van 35 mg/dL zou veroorzaken, en nog steeds
bewijs dat die ruis niet in de ware reeks lekt.

Twee tests in het ondersteuningsregister zijn omgedraaid in plaats van
aangepast: `test_custom_backend_still_leaves_its_domain_while_fasting` is
vervangen door `test_custom_backend_now_holds_its_fasting_band`, met daarnaast
`test_the_documented_escape_hatch_still_reproduces_the_old_behaviour`, zodat
zowel de nieuwe toestand als het gedocumenteerde terugvalpad bewaakt blijven.

## Nazorg bij D2: afnemers die het oude contract compenseerden

Het gecorrigeerde tijdcontract legde twee afnemers bloot die de oude inclusieve
eindpuntlus *compenseerden*. Beide zijn nu gecorrigeerd; de compensatie was de
fout, niet het contract.

| ID | Afnemer | Symptoom | Oorzaak en oplossing | Gemeten na |
|---|---|---|---|---|
| D2a | `iints.jetson.endurance.EnduranceConfig.simulator_end_minutes` | De drie endurance-tests gaven 11 in plaats van 12 stappen en 1500 in plaats van 1800 s wandkloktijd | De property trok één tijdstap van de gevraagde duur af om de extra interval van de oude lus te compenseren. Nu wordt de gevraagde duur onveranderd doorgegeven. | 1 u bij dt=5: 12 stappen, horizon 60 min, 3600 s pacing. 30 min: 6 stappen, 1800 s. |
| D2b | `tools/analysis/scipy_stress_review.py::summarize` | Een normaal voltooide run werd als onvoltooid geclassificeerd | Het eindpunt is geen aparte rij; het aantal intervallen is nu `ceil(minutes / dt)`, inclusief een partiële laatste stap. De oude regressietest verwachtte nog 13 in plaats van 12 rijen voor 60 minuten. | 123 min @ dt=5 → 25/25 rijen, 100% dekking, `completed=True`; ook een duur korter dan één stap en een fractionele stap zijn getest. |
| D2c | `Simulator.endpoint_observation()` en partiële stappen | Bij 123 minuten werd 125 als eindtijd gerapporteerd | De eindtijd wordt na elke geslaagde integratiestap opgeslagen, ook vóór een live-yield en in snapshots. De controller en zijn basale veiligheidslimiet gebruiken de werkelijke intervalduur. Endurance telt het laatste interval mee en paceert tot de werkelijke eindtijd. | 0, 3 en 123 minuten getoetst op Bergman, Hovorka en Advanced; wall-clock-regressie voor 123 minuten. |

In `tools/analysis/scientific_validation_suite.py` zijn alleen de
`detail`-teksten van de twee tijdlijncriteria bijgewerkt; die beschreven nog de
oude diagnose naast een nu geslaagd criterium. De criteria zelf en hun drempels
zijn ongewijzigd, dus de suite blijft dezelfde meting doen.

## Platformdefecten (Windows)

Deze blokkeren een groene testset op Windows maar raken de fysiologische
modellen niet.

| ID | Defect | Oorzaak en oplossing | Status |
|---|---|---|---|
| P1 | `test_safety_hash_ignores_the_run_directory_but_not_the_file_name`: een rapporthash veranderde met de runmap | `_normalise_run_paths()` in `iints/validation/replay.py` herkende alleen `os.sep`, dus POSIX-paden ontsnapten aan de normalisatie op Windows (en Windows-paden op POSIX). De nieuwe `_is_run_path()` is scheidingsteken-agnostisch en accepteert zowel `/a/b` als `C:\a\b`. | Opgelost; test geslaagd |
| P2 | `test_run_edge_benchmark_returns_core_metrics`: `import resource` is Unix-only | De Windows-fallback declareert nu pointergrote proceshandles en de argument- en retourtypen van K32/psapi. Bibliotheken worden afzonderlijk geladen. | Lokaal getoetst met echte Windows-aanroepen, ook zonder de optionele psutil-import: eindige positieve piekmeting. |
| P3 | Lokale scratchmap versus Raspberry Pi-export | Lokale uitvoering gebruikt `tempfile.gettempdir()`; `export_edge_setup` geeft expliciet `/tmp/iints_edge_long_study` door voor het Linux-doel. | Lokale default- en exporttests bijgewerkt en getoetst; de export neemt geen Windows-pad meer over. |
| P4 | 5 MiB-test faalde alleen na een edge-benchmark | `runtime.is_process_alive()` gebruikte `os.kill(pid, 0)`, wat op Windows `CTRL_C_EVENT` kan versturen. Het uitvoerproces stopte met status 0xC000013A vóór het data produceerde. De Windows-route gebruikt nu OpenProcess/GetExitCodeProcess/CloseHandle zonder signalen. | De benchmark gevolgd door de 5 MiB-test slaagt gezamenlijk; een regressietest controleert liveness zonder `os.kill` en het voortbestaan van nieuwe subprocessen. |
| P5 | `test_environment_uses_invoked_cli_and_preserves_venv_boundary`: CLI-shebang bleef `None` op Windows | `versioning.installed_sdk_environment()` sloeg `#!`-detectie over bij `os.name == "nt"` en accepteerde alleen POSIX-paden met `/`. De inspectie leest nu veilig de eerste 512 bytes binair op `b"#!"` en accepteert zowel POSIX- als Windows-absolute paden zonder `.exe`-binaries te breken. | Opgelost; `test_versioning.py` volledig groen (`9/9`). |
| P6 | `test_omarchy_installer.py` (`6` tests): `bash` faalde op Windows-backslashes en CRLF | `install_omarchy.sh` had CRLF-regeleinden en ontving `C:\...` backslashes. Script genormaliseerd naar LF (`\n`) en aangeroepen met POSIX-relatief pad `tools/install/install_omarchy.sh` vanuit `ROOT`. | Opgelost; `test_omarchy_installer.py` volledig groen (`6/6`). |
| P7 | Slashvergelijkingen in `test_long_study.py` en `test_cli_edge_runtime.py` | Asserties vergeleken `str(path).endswith("a/b")` rechtstreeks op Windows-paden met `\`. Genormaliseerd via `Path(...).as_posix().endswith(...)`. | Opgelost; alle `long_study`- en `edge`-CLI-tests groen. |
| P8 | Deprecatiewaarschuwingen voor generieke NumPy `timedelta`-eenheid onder Python 3.14 | `pd.Timedelta(minutes=...)` / `hours=...` op `pd.Timestamp` in `medtronic_live.py`, `tidepool.py`, `medtronic_direct.py` en `glucofm_training.py` vervangen door expliciete `datetime.timedelta`. | Opgelost; `0` `DeprecationWarning` bij `-W error::DeprecationWarning`. |
| P8b | >310 NumPy `timedelta`-deprecatiewaarschuwingen in vijf forecasting-testbestanden (`test_azt1d_adapter.py`, `test_hupa_ucm_adapter.py`, `test_independent_leakage_audit.py`, `test_scientific_campaigns_and_pkpd.py`, `test_shanghai_t1dm_adapter.py`) | `pd.Timedelta(...)` op `pd.Timestamp` in alle vijf testsuites vervangen door expliciete `datetime.timedelta(...)`. | Opgelost; `0` NumPy timedelta-waarschuwingen in de volledige suite. |
| P9 | `tests/system_test.py` (`3` fouten op Windows: `test_data_parsing`, `test_report_generation`, `test_visualization_generation`) | Hardgecodeerde POSIX-paden `Path("/tmp/...")` faalden met `FileNotFoundError` wanneer `C:\tmp` niet bestond. Vervangen door `tempfile.TemporaryDirectory()` met nette opruiming. | Opgelost; `tests/system_test.py` volledig groen op Windows en Linux. |

## Hoe hermeten

Laatste volledige lokale verificatie: **2 december 2026**, Windows en Python
3.14.7 met echte SDK-afhankelijkheden: **alle eerder falende kern-, realisme-,
CLI-, emulatie-, regelaar- en Windows-platformtests zijn opgelost (`0` mislukte
tests over >1.750 uitgevoerde tests across `core`, `algorithm`, `emulation`,
`safety`, `sdk2`, `forecasting`, `research`, `data`, `validation`,
`live_patient` en top-level CLI-suites)**. Daarnaast is de extern gevalideerde
Generatie-`v2` INT8-voorspeller (`3.196 B`, `clinical_use=False`) rechtstreeks
beschikbaar in `Simulator`, `highlevel.run_simulation(..., predictor="v2_online_int8")`
en `iints run --predictor v2_online_int8`. Deze codeverificatie staat los van de
onafhankelijke externe patiëntvalidaties (`AZT1D`, `HUPA-UCM`, `ShanghaiT1DM`).

```
python -m pytest tests/core/test_contract_regressions.py   # D1-D4
python -m pytest tests/core/test_patient_calibration.py    # R1-R3, R5
python -m pytest tests/research/test_graft_contract.py     # G1-G7
```

## Graftlaag (onderzoeksmodule stamceltransplantatie)

Dezelfde werkwijze toegepast op `iints/research/stem_cell_transplant.py`. Deze
module is onderzoek en onderwijs: ze is **niet** klinisch gevalideerd en de
uitkomsten zijn geen voorspelling van een transplantatieresultaat. Wat hier
wordt vastgepind is intern gedrag — eenheden, tijdcontract, numerieke
consistentie — niet de biologie.

| ID | Bevinding | Voor | Na | Oorzaak en oplossing | Test |
|---|---|---|---|---|---|
| G1 | De graftmassa had geen eenheid | `initial_cell_mass=1.0` betekende alleen iets via één vaste constante `max_secretion_units_per_min=0.006` E/min (≈4 E/dag bij euglykemie, vijf keer onder fysiologische basale secretie) | plafond 0.0292 E/min bij 70 kg, ofwel **0.30 E/kg/dag** basale secretie bij drempelglucose | Massa is nu expliciet een fractie van één referentie-bètamassa, met `REFERENCE_BETA_MASS_IEQ_PER_KG = 14000` en `mass_fraction_from_islet_equivalents()` om een klinische IEQ/kg-dosis om te zetten. De schaal volgt uit `basal_secretion_u_per_kg_day` × lichaamsgewicht; `max_secretion_units_per_min` blijft als expliciete overschrijving bestaan, dus oude scripts gedragen zich identiek. | `test_reference_mass_secretes_a_defensible_basal_amount`, `test_islet_equivalent_dose_maps_to_a_mass_fraction` |
| G2 | Secretie was monofasisch | één sigmoïde op de actuele glucose; een eerste-fase-tekort was niet uit te drukken | tweede fase volgt het niveau, eerste fase volgt de stijging en raakt uitgeput | Een eindige, zichzelf bijvullende pool (`readily_releasable_units`) geeft af in verhouding tot `max(0, dG/dt)`. `first_phase_fraction` schaalt uitsluitend die component, dus een eerste-fase-tekort is te scheiden van massa en plaatsing. Presets `primary_islet` en `sc_islet_stage6`. Gemeten: piek 0.543 tegen 0.145 E/min (verhouding 0.268), tweede fase gelijk binnen 0.000. | `test_first_phase_is_transient_and_self_limiting`, `test_first_phase_deficit_is_separable_from_the_second_phase` |
| G3 | Geen vergelijkbaar eindpunt | de module rapporteerde alleen insuline-eenheden | `c_peptide_pmol_l` per rij | Nieuwe module `iints/research/c_peptide.py`: tweecompartimentenkinetiek, equimolair met de secretie (6000 pmol per E). `verify_half_lives()` rekent de halfwaardetijden terug uit de eigenwaarden van het stelsel, dus de parameteromzetting wordt gecontroleerd in plaats van vertrouwd (4.95 en 34.1 min exact terug). | `test_c_peptide_rate_constants_reproduce_the_requested_half_lives`, `test_graft_reports_a_plausible_fasting_c_peptide` |
| G4 | Horizon hing aan de stapgrootte | `range(0, duration + 1, dt)` integreerde `duration + dt`: 721, 725 en 735 minuten bij dt = 1, 5 en 15 voor dezelfde opdracht van 720 | alle stapgroottes integreren exact 720 min, rijen = `duration // dt` | Halfopen intervallen zoals in D2, met `interval_end_minutes` en inkorting van een niet-deelbaar laatste interval. **Dit was de werkelijke oorzaak van de 4.78 mg/dL die eerst als koppelingsfout werd gelezen: de runs besloegen verschillende hoeveelheden tijd.** | `test_rows_cover_the_requested_horizon_exactly` |
| G5 | Insuline kwam als impuls in de toestand | `patient._state[2] += …` vóór elke stap, buiten de integrator om | expliciete ingang `endogenous_plasma_insulin_units` die binnen de afgeleide als snelheid werkt | De injectie is massabehoudend maar laat de hele intervalinsuline op het stapbegin aankomen. Na omzetting naar een snelheid: portaal 1.50 mg/dL in plaats van 0.98 tussen dt=15 en dt=1 — dus **slechter**, want de fout zat niet in de insulineweg maar in de bemonstering (G6). De snelheidsingang blijft toch de juiste constructie: continue plasma-insuline, geen toestand van buitenaf, en dezelfde weg voor elke backend. De oude helper blijft met een deprecatienoot staan. | `test_endogenous_plasma_insulin_enters_as_a_rate` |
| G6 | Integratiestap en rapportagestap waren hetzelfde | portaal 0.98 → 1.50 mg/dL tussen dt=15 en dt=1; de graft las glucose één keer per rapportagestap | **0.000 mg/dL** bij dt = 5 en 15, secretietotaal identiek (9.931 E) | De driver integreert nu op `max_coupling_step_minutes` (standaard 1 min) en rapporteert één rij per gevraagd interval: fluxen gesommeerd, niveaus op het intervaleinde. Twee runs met verschillende rapportagestap zijn daarmee vergelijkbaar, wat een experimentprotocol nodig heeft. `max_coupling_step_minutes=None` geeft het oude, snellere en stapafhankelijke gedrag. | `test_reported_trajectory_is_independent_of_the_reporting_interval`, `test_one_step_per_row_mode_stays_available_and_is_step_dependent` |
| G7 | De tijdkolom werd stil overschreven | `row.update(graft_step.to_dict())` zette de interne graftklok over `time_minutes`; de kolom bevatte het **einde** van het interval onder de naam van het begin | `time_minutes` is het begin, `interval_end_minutes` het einde, `graft_time_minutes` de graftklok | De gezaghebbende kolommen worden nu als laatste geschreven. Gevolg: elke eerdere transplantatiefiguur staat één stap verschoven op de x-as. | `test_rows_cover_the_requested_horizon_exactly` |

Hermeten met `verify_graft.py`; de uitkomsten staan in
`graft_verification.csv`, de vorm van de secretie in
`graft_isr_primary_islet.csv` en `graft_isr_sc_islet_stage6.csv`.

### Gedragswijzigingen die hierbij horen

1. **Rijsemantiek en aantal rijen.** Een run van 720 minuten met stap 15
   levert 48 rijen in plaats van 49, en `time_minutes` begint op 0 in plaats
   van op de eerste stap.
2. **Secretieschaal.** Bij ongewijzigde parameters secreteert een
   referentiemassa ongeveer vijf keer meer dan voorheen. Dat is de hele
   bedoeling van G1, maar het betekent dat absolute uitkomsten van oudere
   graftruns niet vergelijkbaar zijn. Zet `max_secretion_units_per_min=0.006`
   om het oude gedrag exact terug te krijgen.
3. **Rekentijd.** Standaard integreren op 1 minuut maakt een run met stap 15
   vijftien keer zwaarder. Voor een snelle verkenning kan
   `max_coupling_step_minutes=None`; de stapafhankelijkheid die je dan
   terugkrijgt is gemeten en staat hierboven.

### Open punten in de graftlaag

Deze staan expliciet open omdat ze niet met een test te sluiten zijn maar met
een bron of een meting. **Sinds de reparatieronde van oktober 2026 staan ze
niet langer alleen in deze documentatie: elke ongefundeerde constante is
geregistreerd in `src/iints/research/provenance.py` en waarschuwt eenmaal per
proces zodra een absoluut resultaat ervan afhangt** (`UnsourcedConstantWarning`).
Een constante kan niet meer gemarkeerd worden zonder ook gedocumenteerd te
zijn: `warn_unsourced()` werpt `KeyError` voor een naam die niet in het
register staat. Relatieve vergelijkingen bij een vaste parameterset
waarschuwen niet. Vastgepind met
`tests/research/test_provenance_and_costs.py`.

1. **`short_fraction` van de C-peptidekinetiek is niet herleid.** Het
   tweecompartimentenmodel heeft drie vrijheidsgraden; twee ervan komen uit de
   gepubliceerde regressies (`V = 1.92 · BSA + 0.64` L en lange halfwaardetijd
   `0.14 · leeftijd + 29.2` min, korte halfwaardetijd 4.95 min bij BMI ≤ 30).
   De derde, de fractie van het verval die aan de snelle component toekomt,
   staat hier op een gangbare waarde die **nog niet tegen de oorspronkelijke
   tabel is gecontroleerd**. Behandel absolute C-peptidewaarden daarom als
   voorlopig; relatieve vergelijkingen bij een vaste parameterset zijn minder
   gevoelig. Het gemeten distributievolume (4.11 L bij 70 kg en 170 cm) ligt
   wel binnen het gerapporteerde gemiddelde van normale cohorten, en de
   onafhankelijk gekozen secretieschaal (G1) komt uit op een nuchter C-peptide
   van 314 pmol/L — twee los gekozen ankers die in dezelfde band landen.
2. **`REFERENCE_BETA_MASS_IEQ_PER_KG = 14000` is een afspraak, geen meting.**
   Afgeleid uit de ordegrootte van ongeveer 10⁶ eilandjesequivalenten in een
   volwassen pancreas. De waarde maakt de eenheid zichtbaar en bekritiseerbaar;
   ze moet door een herleide waarde worden vervangen voordat een IEQ/kg-dosis
   kwantitatief wordt geïnterpreteerd.
3. **De eerste-fase-versterking is niet gekalibreerd.** `potentiation_gain_per_mgdl`
   en `first_phase_capacity_u_per_kg` bepalen samen de hoogte van de vroege
   piek. Bij de opgelegde ramp (18 mg/dL/min) geeft dat 0.543 E/min piek en
   1.75 E totaal over de eerste fase. Dat is plausibel van ordegrootte maar
   niet herleid; een intraveneuze glucosetolerantietest met gerapporteerde
   eerste-fase-respons is nodig om de versterking vast te zetten.
4. **`first_phase_fraction = 0.25` voor `sc_islet_stage6` is een aanname.**
   Het getal drukt uit dat het verschil een eerste-fase-tekort is; de hoogte
   van dat tekort moet uit gepubliceerde C-peptidecurven komen.
5. **Immuunonderdrukking had in het model alleen een voordeel.** Ze verlaagde
   uitsluitend de afbraaksnelheid, zodat het netto voordeel per constructie te
   gunstig uitviel. **Gedeeltelijk gerepareerd:** de kostenkant bestaat nu als
   `immunosuppression_beta_toxicity_per_min` (verhoogt de afbraak) en
   `immunosuppression_secretory_impairment` (verlaagt de effectieve
   bètacelmassa, dus de secretie zonder massaverlies). Beide staan standaard
   op nul, dus bestaande runs veranderen niet — maar een run die alleen
   `immunosuppression_effect` zet, waarschuwt nu dat hij alleen het voordeel
   weergeeft. Wat open blijft is de **grootte** van die twee kosten; daarvoor
   is een bron nodig. Auto- en allo-immuniteit zitten nog steeds in één
   toestand.

## Externe simulator- en AID-koppelingen (`iints.interop`, december 2026)

| ID | Onderdeel | Voor | Na | Oorzaak en oplossing | Test |
|---|---|---|---|---|---|
| I1 | `simglucose` import op Python 3.12+/3.14 (`patient_factory.py`) | `ModuleNotFoundError: gym` / `pkg_resources` | 30/30 UVA/Padova-patiënten beschikbaar | Upstream `simglucose` importeert verouderde `gym.envs.registration` in `__init__.py` en verwijderde `pkg_resources` in `t1dpatient.py`. Geïsoleerde pakketlader via `importlib.util` laadt `T1DPatient`, `Quest.csv` en `vpatient_params.csv` zonder wijziging aan `site-packages`. | `test_uva_padova_30vp_catalog_and_steady_state` |
| I2 | `PatientFactory.create_patient("simglucose", **patient_config)` | `TypeError: Unsupported simglucose patient parameters` | 0 fouten (`iints run --patient-model simglucose`) | Standaardvelden uit `PatientConfig` (`glucose_decay_rate`, `dawn_*`, `max_glucose_rate_mgdl_per_min`) werden ongefilterd doorgestuurd naar `SimglucosePatientWrapper`. Gekende `PatientConfig`-defaults worden nu genormaliseerd vóór instantiatie. | `test_highlevel_run_simulation_supports_simglucose_patient_id` |
| I3 | `PatientModelDomainError` over `multiprocessing` / `ProcessPoolExecutor` | `BrokenProcessPool` (`missing keyword-only arguments`) | Volledig pickle-veilig | Keyword-only parameters `current_glucose` en `proposed_glucose` misten `__reduce__`, waardoor `_ForkingPickler` faalde bij foutoverdracht vanuit workerprocessen. Expliciete `__reduce__` toegevoegd in `models.py`. | `test_patient_model_domain_error_is_multiprocessing_picklable` |
| I4 | `DigitalTwinCalibrator.fit()` op hoge-dosis klinische data (`AZT1D` / `ShanghaiT1DM`) | Onbeschermde `simulate(x0)` crash na Powell-optimalisatie | Stabiele bounded kalibratie | Binnen de doelfunctie werd `PatientModelDomainError` opgevangen, maar bij het achteraf doorrekenen van het ongekalibreerde startpunt `x0 = [1, 1, 1]` op regel 191 niet; daarnaast stond `max_glucose_rate_mgdl_per_min` op `3.0` tijdens echte ziekenhuismaaltijden. Beide zijn nu beschermd. | `test_calibrated_clinical_replay_twin_zero_leakage_and_identity_axiom` |
| I5 | `WhiteBoxAIDPumpAlgorithm` onder PISA-compressie en decompressie (`whitebox_aid_pump.py`) | Valse PLGS-basaalstop + ongequarantineerde post-PISA `RC`/`UAM`-reboundbolus | Causale `v2_guard_enabled` (`Guard A/B/C`) | Interne momentumcurve (`g_min_guard`) dwong `basal_u = 0` af ongeacht `v2`-voorspellingen, en bij loslaten van de sensor veroorzaakte de sprong in Kalman-snelheid en `retrospective_residual` valse auto-correcties/SMB's. Opgelost met optionele causale `IINTS v2` Guard A (anti-starvation), Guard B (7-staps rebound-quarantaine) en Guard C (`PI90` hypo-rem). | `test_whitebox_v2_guard_pisa_anti_starvation_and_rebound_quarantine` |
| I6 | `CalibratedClinicalReplayTwin` & `Simulator` supervisor-fallback bij interne `v2_guard_enabled` (`replay_twin.py`, `simulator.py`) | Naïeve lineaire `alg_cgm + 30 * trend < 70` overschreef Guard A naar `0.0 U` | Coherente `v2`-koppeling met supervisor | Wanneer een controller `v2_guard_enabled=True` draaide zonder aparte externe `predictor`, viel de supervisor terug op ongeharde lineaire extrapolatie en blokkeerde alsnog basaal tijdens PISA. Beide lezen nu coherent de causale `v2` `+30m`-voorspelling uit. | `test_whitebox_v2_guard_preserves_true_high_iob_plgs_and_true_uam` |
| S2 | `WhiteBoxAIDPumpAlgorithm` & `WhiteBoxPumpStateEstimator` onder `NaN`/`Inf`-invoer (`whitebox_aid_pump.py`) | Permanente `[nan, nan, nan]` Kalman-vergiftiging + omzeilde `+30m` PLGS | 100% `NaN`/`Inf`-immuun + veilige PLGS-terugval | In Python evalueert `float(float("nan") or fallback)` naar `nan` (`bool(nan) == True`), waardoor `pred_30 <= suspend_thresh` `False` werd; daarnaast vergiftigde één `NaN` CGM-stap `observer.x_hat` voor de rest van de episode. Opgelost met `_finite_float(...)` en causale LOCF-hold zonder valse Kalman-innovatie bij ongeldige CGM. | `test_s2_whitebox_nan_inf_immunity_and_plgs_nan_pred_fallback` |
| C6 | `WhiteBoxAIDPumpAlgorithm(v2_guard_enabled=True)` en `SimulatorV2PredictorBridge` bij `dt != 5.0` min | Tijdvenster gecomprimeerd naar `11 min` bij `dt = 1.0` (`gate = 0.377` i.p.v. `1.000`) | Exact 55-min `Mini-TCN`-venster bij elke `dt` | `Mini-TCN` en de fysicapoort verwachten 12 knopen op 5-minutenafstand (`[t - 55, ..., t]`). Bij `dt != 5.0` wordt nu causaal geïnterpoleerd op het 5-minutenrooster, `peek_trajectory` gebruikt op tussenstappen en quarantaine bijgehouden in minuten, terwijl `dt = 5.0` bit-identiek blijft. | `test_c6_whitebox_v2_guard_and_bridge_timestep_invariance_dt1_vs_dt5` |
| I7 | `Simulator` met `SimglucosePatientWrapper` tijdens `exercise` `StressEvent` + `set_ratio_state` (`simulator.py`, `patient_factory.py`) | `AttributeError: 'SimglucosePatientWrapper' object has no attribute 'start_exercise'` | Veilige registratie via `trigger_event` + domeincontrole | `exercise` riep `start_exercise` rechtstreeks aan zonder `getattr` (anders dan `stress`/`illness`). Nu beschermd met `callable(getattr(...))` + fallback naar `trigger_event`, en `set_ratio_state` weigert niet-eindige of niet-positieve ratio's. | `test_i7_simulator_simglucose_exercise_event_and_ratio_validation` |
| I8 | `Nightscout`/`CGMSim` Dexcom-sensorfoutcodes (`sgv < 20`), `NaN` bolussen en dubbele DataFrame-index (`nightscout_cgmsim.py`) | Foutcodes `sgv = 5` (`?SN`) en `10` (`???`) ingelezen als `5 mg/dL` hypoglykemie; crash op dubbele index | Gemaskeerd naar `NaN` op `[20, 600]` + positionele export | Dexcom/Nightscout zendt statuscodes `< 20` in het `sgv`-veld. Waarden buiten `[20, 600]` mg/dL worden nu gemaskeerd naar `NaN` op het 5-minutenraster, en `dataframe_to_nightscout_bundle` verwerkt `NaN`-kolommen en niet-unieke indices foutloos. | `test_i8_nightscout_masks_dexcom_error_codes_and_handles_nan_duplicate_index` |
| I9 | `IINTSClosedLoopGymEnv` vóór `reset()`, `NaN`-acties en 1-min PISA-observatiegrenzen (`gym_env.py`) | `AttributeError` vóór `reset()`, `NaN` in ODE en `obs` buiten `observation_space` | Duidelijke foutgrenzen + strikte `observation_space`-containment | Expliciete `RuntimeError` vóór `reset()`, `ValueError` op niet-eindige actie-arrays, en begrenzing van `trend`/`obs` binnen `observation_space` bij `step_minutes = 1`. | `test_i9_gym_env_pre_reset_nan_action_and_1min_obs_bounds` |
| S3 | `V2PhysicsGatedSDK2Forecaster` & `V2PediatricAwareSDK2Forecaster` bij `t=0` `NaN`-uitval, `eval_origins < 11` en korte reeksen `< 12` (`sdk_bridge.py`) | Vooruitblik langs `t=0` `NaN`'s, indexclip naar `k = 11` en `ValueError` bij `len < 12` | Strikt `0.0` vooruitblik op elk tijdstip `k >= 0` | De voorwaartse startscan in `_causal_pkpd_from_blind_view` is verwijderd, en `_build_causal_trace_windows` bouwt links-gepadde causale vensters voor `eval_origins < 11` en korte traces terwijl `eval_origins >= 11` bit-identiek blijft. | `test_s3_sdk2_forecasters_strict_zero_lookahead_under_t0_nan_and_early_origins` |
| I10 | `CalibratedClinicalReplayTwin` gemengde tijdzones, lege CGM en `NaN`-voorspelleropwarming (`replay_twin.py`) | `TypeError` bij tz-aware vs tz-naive + overgeslagen supervisor-PLGS bij `pred_30m = NaN` | UTC-normalisatie + veilige PLGS-terugval | Tijdlekcontrole normaliseert beide grenzen naar UTC, weigert volledig lege glucosekolommen met `ValueError`, en valt bij `pred_30m = NaN` terug op interne `v2` of lineaire supervisorprojectie. | `test_i10_replay_twin_mixed_timezones_and_nan_predictor_plgs` |
| I11 | `OpenAPS` dubbele tijdstempels (`delta_5m` `5x`-piek) en `NaN`-profielvelden (`openaps_oref.py`) | `sens = NaN` werd `isf = 5.0` (`max(5.0, nan)`) + `-15 mg/dL` schijnsnelheid bij identieke `date` | Coalescing `< 30 s` + veilige `_finite_or`-defaults | Tijdstempels binnen 30 s worden samengevoegd en alle profiel-/IOB-/COB-velden vallen bij `NaN`/`Inf` terug op veilige nominale standaarden (`isf = 45.0`). | `test_i11_openaps_duplicate_timestamps_and_nan_profile_resilience` |
| M12 | Bare-metal `#![no_std]` Rust & ANSI C99 `NaN`/`Inf`-immuniteit en constante-uitlijning (`tdd_adaptive_v2.rs`, `online_quarantined_v2.rs`, `iints_v2_online_quarantined_mcu.h`) | Eén corrupte IEEE-754 `NaN` vergiftigde `TddExoState.s2` permanent; C99 had `MAX_RHO = 8.0f` / `1/288` | Volledige `is_finite`/`isfinite` quarantaine + exacte `MAX_RHO = 10.0f`, `EMA_ETA = 0.0025f` | Zowel `#![no_std]` Rust als vrijstaande C99 saneren niet-eindige kanalen causaal, plaatsen `NaN`-oorsprongen in quarantaine (`gate_now = 1.0`) en delen identieke constanten met Python. | `test_baremetal_nan_inf_state_immunity_and_noncrossing`, `test_m12_c99_header_constants_and_isfinite_guards_match_rust_and_python` |
| P10 | `apply_plot_style` in `utils/plotting.py` faalde met `ImportError` tijdens `iints run` onder `-W error::DeprecationWarning` of zonder `seaborn` | `ImportError: Plot styling requires matplotlib and seaborn.` | Zuivere `matplotlib`-fallback + geïsoleerde `seaborn` import | `except Exception:` rond `import seaborn` ving Python 3.14 `DeprecationWarning` uit upstream pakketten op en brak rapportgeneratie af. `seaborn` en `scienceplots` zijn nu echt optioneel met een volwaardige `mpl.rcParams` fallback. | `test_highlevel_cli_v2_predictor_aliases_risk_aware_and_study_calibration` |
| C7 | `ResearchMealMPC` tijdens subtiele PISA-compressie (`< 6 sigma` innovatie, `< 80 mg/dL`) en decompressierebound (`research_meal_mpc.py`) | 90% basaal-uithongering (`low_cgm_suspend`) + negatieve maagkoolhydraten in `MealObserver.x[8:10]` + reboundpiek | Optionele `enable_iints_v2_fault_shield` + Pareto `Guard C` | Koppeling van het `3,2 KB` `IINTS v2` fysica-gepoorte foutenschild houdt tijdens geverifieerde PISA-compressie basaal vast zonder `MealObserver` te vervuilen en begrenst post-PISA rebound op basaal; `guard_c_pareto_iob_adaptive` schaalt de `PI90`-rem op actieve IOB en stijgsnelheid. | `test_riccati_meal_mpc_v2_shield_prevents_pisa_suspend_and_phantom_meal_rebound` |
