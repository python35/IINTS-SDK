# Welk patiëntmodel wordt waarvoor ondersteund

> Beslisdocument bij roadmappunt 2. Het bijbehorende beleid staat als data in
> `iints/core/patient/support.py` en wordt afgedwongen door
> `tests/core/test_patient_support_thresholds.py`. Dit document is de
> leesbare versie van diezelfde tabel; wijken ze af, dan is de code leidend
> en is dit document stuk.
>
> Onderzoek en onderwijs. Geen klinische validatie.

Vier patiëntmodellen aanbieden zonder te zeggen waarvoor elk bedoeld is, legt
de moeilijkste vraag bij de gebruiker: *welke uitkomst mag ik geloven?* Dit
document beantwoordt die vraag per model, in de vorm van gedragseisen die een
release kunnen laten falen.

Waarom gedrag en niet parameters: de parameters van deze modellen zijn niet
individueel meetbaar, hun gedrag wel. Een eis op een parameterwaarde is
daarom niet te weerleggen; een eis op de nuchtere drift, de gerealiseerde
insulinegevoeligheid of het verloop na een pompstop wel.

## 1. De acht acceptatiebanden

Elke band heeft grenzen, een protocol en een herkomst. De herkomst staat
erbij omdat het verschil uitmaakt of een grens uit de literatuur komt of een
ontwerpeis van dit project is.

| Band | Eenheid | Grenzen | Herkomst |
|---|---|---|---|
| Nuchtere drift over 24 u | mg/dL | 0 – 30 | literatuur: klinische basaaltest |
| Laagste glucose nuchter | mg/dL | ≥ 70 | ontwerpeis |
| Stijging na pompstop (u 1 → u 4) | mg/dL/min | 0.20 – 1.20 | literatuur met marge: occlusiereeksen 0.36 – 0.81, gemiddeld 0.62 |
| Gerealiseerde ISF / ingestelde ISF | — | 0.75 – 1.25 | ontwerpeis |
| Piektijd plasma-insuline | min | 40 – 90 | literatuur: snelwerkende analogen; Ruan e.a. 59.2 ± 14.4 min bij kinderen |
| Spreiding glucose over 0.5× – 1.5× basaal | mg/dL | ≥ 20 | ontwerpeis |
| Afwijking 6 u na gedekte maaltijd | mg/dL | −30 – +30 | ontwerpeis |
| Laagste glucose na gedekte maaltijd | mg/dL | ≥ 70 | ontwerpeis |

Twee protocollen verdienen aandacht, omdat ze een andere vraag stellen dan je
op het eerste gezicht zou denken.

**Gerealiseerde ISF wordt gepaard gemeten.** Twee identieke patiënten, één met
en één zonder bolus van 1 E, en de grootste afstand tussen beide trajecten
gedeeld door de bolusgrootte. Zonder die paring krijgt een zelfregulerend
model krediet voor het terugkeren naar zijn eigen setpoint.

**De basale dosisrespons bouwt de patiënt één keer en herprogrammeert de
pomp.** Dat is de titratievraag. Bouw je per basaalstand een nieuwe patiënt,
dan stel je een andere vraag en krijg je bij de Hovorka-backends 0 mg/dL,
omdat hun gevoeligheidsschaal bij constructie uit de basaalstand wordt
afgeleid. Beide metingen zijn geldig; ze gaan alleen niet over hetzelfde.

## 2. Gemeten gedrag per model

Alles bij ISF 50 mg/dL/E, doel 120 mg/dL, basaal 0.8 E/u (bij de gekalibreerde
variant: afgeleid 0.643 E/u), koolhydraatratio uit het model zelf. Vet =
buiten zijn band.

| Band | hovorka (gekalibreerd) | hovorka | bergman | advanced | custom |
|---|---|---|---|---|---|
| Nuchtere drift 24 u | 0.00 | 0.00 | 0.02 | 0.04 | **99.06** |
| Laagste glucose nuchter | 120.0 | 120.0 | 120.0 | 120.0 | **20.9** |
| Pompstop-helling | 0.41 | 0.41 | **0.05** | 0.43 | **0.00** |
| ISF-verhouding | 0.85 | **0.73** | **0.08** | **0.08** | **—** |
| Piektijd insuline (min) | 64 | 64 | 80 | 80 | **—** |
| Basale spreiding | 179.6 | 179.6 | **14.2** | 35.7 | **2.2** |
| Maaltijdafwijking 6 u | +0.85 | **−45.60** | +7.17 | +7.08 | **—** |
| Laagste glucose maaltijd | 120.0 | 73.0 | 120.0 | 120.0 | **—** |
| Banden gehaald | **8 / 8** | 6 / 8 | 5 / 8 | 7 / 8 | 0 / 8 |

Een streepje betekent dat de run het verklaarde domein van het model verliet;
er wordt niets geëxtrapoleerd.

## 3. Status en scope per model

### `hovorka_calibrated` — ondersteund

```python
patient = HovorkaPatientModel.from_clinical_targets(
    insulin_sensitivity=50.0, target_glucose_mgdl=120.0, auto_carb_factor=True)
```

Het enige model dat alle acht banden haalt. Scope: fysiologische studies —
basaaltitratie, correctiedosering, pompstoring en occlusie, maaltijdrespons,
en controllervergelijkingen waarin de patiënt niet de verstorende factor mag
zijn.

De basaalstand is hier een **afgeleide grootheid**, geen invoer: hij volgt uit
de nuchtere balans bij de doelglucose. `basal_insulin_rate` meegeven aan deze
constructor ondermijnt de kalibratie. Constructie draait korte simulaties en
is dus trager; bewaar `patient.calibration` en speel hem terug met
`HovorkaCalibration.build()`.

Geverifieerd bij ISF 40, 50 en 60. Daarbuiten is het toegestaan maar niet
getoetst — dat is één rasterrun werk, geen principieel bezwaar.

### `hovorka` — beperkt

De gewone constructor neemt de basaalstand als invoer en schaalt de
insulinegevoeligheid daarnaartoe. Daardoor haalt hij zes banden, maar **alleen
op zijn werkpunt**: bij ISF 40 is de nuchtere drift 71.5 mg/dL en bij ISF 60
44.8 mg/dL. De gerealiseerde ISF blijft steken op 0.73 van de ingestelde
waarde, en een gedekte maaltijd wordt daardoor overgecorrigeerd tot 45.6 mg/dL
onder de uitgangswaarde.

Blijft bestaan voor reproduceerbaarheid van eerdere studies en omdat de
gekalibreerde variant erop gebouwd is.

### `bergman` — beperkt

Scope: software- en controllerstudies — timing, sampletijden,
veiligheidstoezicht, interfacegedrag, lange runs. Het model regelt zichzelf
terug naar zijn beginglucose, wat het stabiel en goedkoop maakt maar geen
weergave van type 1 diabetes.

**Let op de valkuil:** dat dit model de nuchtere band haalt, is geen bewijs van
realisme. Het evenwicht ligt per constructie op de beginglucose; de band halen
is hier een tautologie. Wat het model wél diskwalificeert voor fysiologische
uitspraken is het omgekeerde: na een pompstop stijgt de glucose met 0.05
mg/dL/min in plaats van de klinische 0.36 – 0.81, en een correctie van 1 E
realiseert 0.08 van de ingestelde gevoeligheid.

`insulin_action_reference='plasma_ib'` herstelt de richting van de basale
respons, niet de grootte.

### `advanced` — beperkt

Scope: studies die de extra compartimenten nodig hebben — inspanning, ziekte,
dageraadfenomeen, restcapaciteit van bètacellen — en die het resultaat
kwalitatief lezen. Haalt zeven banden; anders dan de Bergman-kern geeft hij
wél een klinische pompstop-stijging (0.43 mg/dL/min), wat zijn scope ruimer
maakt. Buiten scope blijft correctiedosering: 0.08 van de ingestelde
gevoeligheid.

### `custom` — niet ondersteund voor fysiologische uitspraken

Scope: demonstratie en onderwijs van het softwarepad — apparaatstroom,
interface, logging. Geen enkele uitspraak over glucosegedrag.

Bewust behouden: dit is het model zonder ODE-oplosser en dus het enige dat op
hardware draait waar de andere niet passen. Wat is weggenomen is de claim,
niet het model.

## 4. Welk model is de standaard

`PatientFactory.create_patient(patient_type='auto')` levert vandaag
**Bergman**. Dat blijft zo, en dat is een bewuste keuze met een grens eraan:

- Voor **software-, controller- en interfacewerk** is Bergman de juiste
  standaard: snel, stabiel, geen kalibratiestap, en de eigenschappen die het
  mist doen in dat werk niet mee.
- Voor **elke fysiologische uitspraak** is de standaard
  `HovorkaPatientModel.from_clinical_targets(...)`. Niet omdat hij een hogere
  tijd-in-bereik haalt — dat bewijst niets — maar omdat hij als enige de acht
  banden haalt, en dus als enige een uitkomst oplevert die over de regeling
  gaat in plaats van over de miskalibratie van de patiënt.

Het alias `auto` omzetten naar de gekalibreerde Hovorka is één regel code, maar
het verandert de uitkomst van elke bestaande studie en elke test die op `auto`
leunt. Dat is een aparte, bewuste stap met een eigen testronde; hij staat
hier als voorstel, niet als doorgevoerde wijziging.

## 5. Parameterdomein en wat er geverifieerd is

Het toegestane domein en het geverifieerde bereik zijn **niet hetzelfde** en
worden apart bijgehouden. De SDK accepteert meer dan ze heeft getoetst; stil
afkappen zou precies de vergissing verbergen die dit register zichtbaar moet
maken.

| Grootheid | Toegestaan domein | Geverifieerd |
|---|---|---|
| `insulin_sensitivity` | 10 – 150 mg/dL/E | 40, 50, 60 (gekalibreerd); 30 – 80 (overige) |
| `carb_factor` | 3 – 30 g/E | afgeleid bij de gekalibreerde variant |
| `basal_insulin_rate` | 0.05 – 3.0 E/u | 0.4 – 1.6 E/u |
| `initial_glucose` | 40 – 400 mg/dL | 95 – 180 mg/dL |
| `target_glucose_mgdl` | 80 – 180 mg/dL | 120 mg/dL |

`check_parameter_domain(backend, **waarden)` geeft de overtredingen terug als
leesbare regels. De functie is adviserend: ze dwingt niets af in de
constructors.

## 6. Externe validatie: wat deze banden niet beloven

De acht banden gaan over **intern gedrag**. Ze zeggen niets over de vraag of een
virtuele patiënt een echt mens voorspelt. Die vraag is inmiddels apart gemeten
en het antwoord is negatief: aangedreven met de geregistreerde insuline en
koolhydraten van tien mensen uit AZT1D voorspelt de gekalibreerde Hovorka-
patiënt hun glucose slechter dan de aanname dat er niets verandert — bij 0 van
de 10 personen beter, op elke horizon tot twee uur. Zie
`RESULTAAT_AZT1D_VERGELIJKING_NL.md`.

Dat ontkracht de banden niet; het begrenst wat ermee geclaimd mag worden. Een
model kan intern correct zijn en toch niet voorspellend. Gebruik de term
"gevalideerd" in dit project dus niet zonder erbij te zeggen waartegen.

Na vier vervolgrondes (zie `CONCLUSIE_AZT1D_NL.md`) is die grens scherper te
trekken dan "niet voorspellend". De toetsvensters vallen uiteen in drie strata,
en het model gedraagt zich er verschillend in:

> De gekalibreerde Hovorka-patiënt is, met per persoon geschatte parameters,
> informatief over vensters waarin de maaltijd is gemeld (RMSE 38.2 tegen 40.5
> voor persistentie, 27.8 % van de vensters), en niet daarbuiten.

De grootste resterende fout zit in de 22.7 % van de vensters waar de glucose
stijgt zonder dat er koolhydraten zijn geregistreerd; daar voorspelt het model
21.8 mg/dL te laag. Dat is een **invoerprobleem, geen parameterprobleem**:
opnieuw fitten op uitsluitend rustige vensters haalt de scheve stand in rust weg
(+10.5 → +2.4 mg/dL) en maakt die vensters juist slechter (−21.8 → −35.8). De
gefitte parameters compenseerden een invoer die ontbreekt.

### 6b. Bijgesteld na defect R11 en de kalibratieronde

Twee latere rondes veranderen de getallen hierboven en voegen één harde
gebruiksgrens toe.

**Het meetprotocol was stuk (R11).** De herankering zette alleen `Q1` en liet
het langzame compartiment `Q2` staan. Na de reparatie — en met de nieuwe
`HovorkaPatientModel.anchor_glucose()` — daalt de mediane RMSE op 60 minuten
van 40.8 naar 35.8 mg/dL, beter bij tien van de tien personen. Het model
verslaat persistentie dan bij **7 van de 10** (drempel 8), de systematische
afwijking op 120 minuten is vrijwel nul, en de claim over gemelde maaltijden
wordt harder: winst 2.7 tot 6.4 mg/dL op alle vier de horizonnen met een
95 %-interval dat de nul uitsluit. Zie `RESULTAAT_AZT1D_HERANKERING_NL.md`.

**En dan de gebruiksgrens.** Dezelfde patiënt via de ondersteunde route
`from_clinical_targets()` opzetten — gevoeligheid en basaalstand samen opgelost
voor nuchtere drift nul — maakt de voorspelling juist veel slechter (36.3 →
48.5 mg/dL) en laat het model 20 mg/dL te laag uitkomen. De balans vraagt een
gevoeligheidsschaal van mediaan 0.58 waar het voorspellen er 0.33 wil.

> **Scope.** Een op klinische doelen gekalibreerde Hovorka-patiënt kan niet
> zinvol worden aangedreven met het insulinelogboek van een hybride gesloten lus
> zonder de bijbehorende volledige koolhydraatregistratie. De insuline zit er
> dan wel in en het voedsel niet, en het model zakt weg met het verschil.
>
> Daaruit volgt: gebruik `from_clinical_targets()` voor **in-silico** werk, waar
> de simulatie zelf zowel insuline als maaltijden levert. Tegen **echte
> datasets** zijn gefitte parameters compensatietermen en geen fysiologische
> schattingen, tenzij de maaltijdregistratie volledig is.

Zie `RESULTAAT_AZT1D_KALIBRATIECONFLICT_NL.md`.

### 6c. Bijgesteld na de reparatieronde van 16 oktober 2026

Twee gedragsveranderingen die het register sluit, veranderen deze tabel:

| Backend | Vóór | Na |
|---|---|---|
| `custom` | 0 van 8, niet ondersteund | **7 van 8, beperkt ondersteund** |
| `bergman` | 5 van 8, plasmapiek 80 min | 5 van 8, **plasmapiek 60 min** |
| `advanced` | 7 van 8 | 7 van 8 |
| `hovorka_calibrated` | 8 van 8 | 8 van 8 |

`custom` had geen glucosebalans; sinds M1/M2 balanceert een endogene
productieterm het geprogrammeerde basaal en start de patiënt met de
basaalinsuline van het voorafgaande werkingsvenster al aan boord. Nuchtere
drift 99.06 → 0.00 mg/dL. De enige band die buiten bereik blijft is
`plasma_insulin_tmax_minutes`: het model heeft geen plasmacompartiment en
modelleert insulinewerking rechtstreeks. Daarmee is `custom` niet langer
uitsluitend een demonstratiemodel, maar mag er nog steeds niets over
insulinefarmacokinetiek mee worden beweerd.

`bergman` haalt evenveel banden als voorheen — de drie die het mist (pompstop,
gehaalde ISF, basaalrespons) hebben niets met insulineopname te maken. Wat
veranderde is dat de plasmapiek nu binnen de gerapporteerde 40-60 min voor
snelwerkende analogen valt in plaats van op 80 min te liggen.

Beide veranderingen hebben een gedocumenteerd terugvalpad
(`endogenous_production_scale=0.0`, respectievelijk een expliciet gezette
`insulin_peak_time`), en beide paden worden door een test bewaakt.

### 6d. Bijgesteld na R4 (19 oktober 2026)

`bergman` had geen door insuline onderdrukbare leverproductie, zodat een
pompstop de glucose terugbracht naar Gb in plaats van te laten stijgen: acht
uur na de stop stond hij op 135.8 mg/dL. Met `egp_insulin_suppression`, geleverd
op de uit Hovorka afgeleide 0.392, is dat 186.0 mg/dL en loopt de helling
tussen 1 en 4 uur van 0.061 naar 0.269 mg/dL/min.

| Backend | Banden | Verandering |
|---|---|---|
| `hovorka_calibrated` | 8 van 8 | ongewijzigd |
| `advanced` | 7 van 8 | ongewijzigd |
| **`bergman`** | **7 van 8** | was 5 van 8 |
| `custom` | 7 van 8 | was 0 van 8 (M1/M2) |

Drie van de vier backends halen nu zeven of acht banden, waar dat er in
september nog één was. Elke backend houdt precies één band die hij niet haalt,
en in alle drie de gevallen is die band een eigenschap van de modelstructuur en
geen afstelkwestie:

* `bergman` — `realised_isf_ratio`: een correctie van één eenheid realiseert
  ongeveer een tiende van de ingestelde gevoeligheid. Niet bruikbaar voor
  vergelijkingen van correctiedosering.
* `advanced` — zie paragraaf 3.
* `custom` — `plasma_insulin_tmax_minutes`: het model heeft geen
  plasmacompartiment en modelleert insulinewerking rechtstreeks.

## 7. Hoe een release hierop faalt

```
python -m pytest tests/core/test_patient_support_thresholds.py
```

Twintig tests, ongeveer vijftig seconden, elk getal uit een simulatie en niet
uit een opgeslagen constante. De tests controleren twee richtingen:

1. **Een geëiste band moet gehaald worden.** Een release faalt als een
   ondersteund model wegdrijft.
2. **Een claim van "buiten scope" moet nog waar zijn.** Een release faalt ook
   als iemand een model verbétert zonder het register bij te werken.

Die tweede richting houdt het document eerlijk. Zonder die controle verwordt
een ondersteuningstabel tot een lijst excuses die niemand nog narekent.
