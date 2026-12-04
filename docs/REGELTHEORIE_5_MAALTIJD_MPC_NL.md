# Maaltijdmodel, bevestigde pompafgifte en een onderzoeks-MPC

Deze uitbreiding bouwt voort op de vier regeldelen, maar heeft een andere
status dan een bewezen veilige pomp: **een experimentele regelaar voor
virtuele patiënten**. De lokale wiskunde en softwarecontracten zijn toetsbaar;
de stressproeven laten ook nog hypoglykemie en afgebroken modelruns zien.

## Architectuur en eenheden

`MealLinearModel` neemt de acht toestanden uit de lokale Hovorka-linearisatie
en voegt twee maaltijdtoestanden toe: maaginhoud en darmbeschikbare koolhydraten,
in gram. Voor een maagimpuls M gram en gelijke tijdconstanten tau geldt:

```
q_maag' = -q_maag/tau
q_darm' = q_maag/tau - q_darm/tau
verschijning = 1000 * F * q_darm/tau     [mg/min, ingang glucosepool Q1]
```

De analytische vorm is `q_maag=M exp(-t/tau)` en
`q_darm=M (t/tau) exp(-t/tau)`. De totale verschijning is F*M gram.
Het is een vereenvoudigd maaltijdmodel, geen exacte herbouw van alle
Hovorka-maagcompartimenten. De gekozen 40 minuten en F=0,8 zijn expliciete
onderzoeksinstellingen; er is geen nieuwe patiëntfit mee uitgevoerd.

De toestanden worden diagonaal geschaald voor numerieke conditionering.
Insuline-ingangen zijn afwijkingen van het nominale basaal in **E/uur**;
`predict_insulin` geeft de hoeveelheid in **E per werkelijk interval** terug.
De discretisatie gebruikt de blokmatrix-exponent van SciPy. Tests vergelijken
deze met een onafhankelijke DOP853-integratie en de analytische maaltijdvorm.

## Schatter: gemeten glucose en echte afgifte

De tijdsvolgorde is expliciet:

1. Voorspel van de vorige meting naar nu met de **bevestigde** afgifte.
2. Corrigeer met de huidige CGM-meting, via een Kalman-update in Joseph-vorm.
3. Voeg een aangekondigde maaltijd één keer toe aan de maagtoestand.
4. Bereken een voorstel voor het komende interval.
5. Ontvang na supervisor en pomp de werkelijk afgegeven hoeveelheid.

`InsulinAlgorithm.record_delivery(delivered_units, time_step)` is daarvoor een
optionele hook. De simulator roept hem na een geslaagde patiëntstap aan met
de werkelijke afgifte, inclusief pompuitval en begrenzingen. Bestaande
algoritmen hebben standaard een lege hook. Er wordt geen afgifte verondersteld
op grond van het voorstel. Ontbrekende of dubbele bevestigingen en een
onjuist tijdspad worden geweigerd.

De regelaar leest geen `patient_state`, ware glucosecompartimenten, ware
maaltijden of fysiologisch IOB uit de simulator. Het nominale model is een
offline ontwerpkeuze. Bij initialisatie zijn de niet-gemeten toestanden
nominaal basaal; onbekende bolussen van vóór de start zijn hiermee niet
opgelost. Voor hervatten moet de eigen snapshot gebruikt worden.

De meetmatrix benadert CGM hier rechtstreeks als bloedglucose. Een aparte
sensorvertragings- en gecorreleerde-ruistoestand ontbreekt nog. De stressbank
gebruikt juist een interstitiële tijdconstante van vijf minuten en AR(1)-ruis;
de schattingscovariantie is onder die afwijking geen gekalibreerde onzekerheid.

Een onbekende maaltijd kan via procesruis in de twee maaltijdtoestanden
worden geschat. Dat zijn **getekende latente verstoringen met een maaltijdvorm**,
geen identificeerbare meting van werkelijk gegeten grammen. Negatieve waarden
zijn mogelijk; uit één CGM-signaal is niet bewijsbaar af te leiden of een
afwijking door eten, beweging of een verkeerd patiëntmodel komt.

## Regelaar en bewijs dat wel geldt

Het optimalisatieprobleem gebruikt gemiddeld de voorspellingen voor drie
expliciete combinaties van insulinegevoeligheid en absorptietijd:
`(0,8;1,2)`, `(1;1)` en `(1,2;0,8)`. Dit zijn ontwerpvarianten, geen
gemeten kansen en geen volledige onzekerheidsverzameling.

```
J = gemiddelde_s [ som_k (C x_s,k)^2 + x_s,N' P_s x_s,N ]
    + R som_k (u_k - u_basaal)^2
0 <= u_k <= u_max
```

De eindkosten worden uit de discrete Riccati-vergelijking berekend. De
maaltijdtoestanden zijn onbestuurbaar maar stabiel; er wordt geen
onbestuurbare integrator op z=1 aan de regelkosten toegevoegd. Door R>0 is
deze geconstrueerde kwadratische doelfunctie strikt convex. Er is één optimum.
Een KKT-rest toetst de **ongewijzigde optimalisatie-uitkomst**; een onafhankelijke
SciPy-oplosser geeft in de regressietest dezelfde doelfunctiewaarde.

Een niet-convergerende optimalisatie, een ongeldige CGM-meting of een te grote
genormaliseerde innovatie geeft een voorstel van nul. Een nulvoorstel betekent
dat het systeem onzeker is, niet dat langdurig pompstop veilig is. De
onderzoeksregelaar is daarom niet als standaardalgoritme geregistreerd en
heeft geen koppeling met een fysieke pomp.

## Afzonderlijke begrenzing en haar precieze beperking

Naast het optimum wordt bij iedere ontwerpvariant een traject met **nul
toekomstige afgifte** berekend. De gevoeligheid voor de eerste dosis geeft
een bovengrens voor die dosis ten opzichte van een ingestelde glucosevloer.
De controle kijkt standaard 96 stappen vooruit: acht uur bij stappen van
vijf minuten. Ze kan het voorstel alleen verlagen. Als zelfs pompstop de
vloer kruist, wordt dat als `pump_off_floor_crossing` gemeld: reeds actieve
insuline kan niet worden teruggenomen.

De onderlijn gebruikt de huidige schattingscovariantie maal een ingestelde
factor. Er is **geen extern gekalibreerde dekkingskans** aangetoond. De
vooruitblik conditioneert op geen nieuwe onbekende verstoring. Willekeurige
toekomstige negatieve maaltijden worden niet als Gaussian procesruis in die
vooruitblik verzonnen. De werkelijke toekomstige maaltijd-, inspannings- en
modelafwijkingen blijven hiermee onbegrensd.

Dit is dus een **conditionele scenariofilter**, geen robuust-invariantie- of
klinisch onderschrijdingscertificaat. Het KKT-certificaat geldt vóór deze
filter; de afgegeven eerste dosis hoeft niet meer bij de optimale reeks te
horen. De bestaande SDK-supervisor en pompbegrenzingen blijven aanvullend
actief. Een terminale Riccati-kost alleen bewijst evenmin de veiligheid van
de begrensde niet-lineaire gesloten lus.

## Reproduceerbare stressbank en wat nog openstaat

`benchmark_research_meal_mpc.py` bewaart vóór de eerste uitdaging het protocol,
de instellingen en bronhashes. De eerste ronde omvat 120 runs; de tweede
200 runs met andere ruisreeksen en twee extra gevoeligheidsprofielen. De
eerste ronde leidde tot een langere veiligheidsvooruitblik. Profielen uit die
ronde zijn in ronde twee regressiegevallen, geen nieuwe blinde validatie.

Alle armen gebruiken dezelfde SDK-supervisor en sensor-/pompseeds. Het
regelmodel en de basaalinstelling blijven nominaal, ook bij een andere
werkelijke virtuele gevoeligheid. Er is geen afstemming op de twee nieuwe
profielen. Zaden zijn herhalingen, geen onafhankelijke patiënten.

Een afgebroken run telt als mislukking. De TIR-ondergrens deelt bekende tijd
in bereik door de **gevraagde** tijd, zodat een korte afgebroken run geen
misleidende perfecte score krijgt. Glucose is aan intervalstarts gemeten;
dit blijft een bemonsterde benadering, geen continue-time blootstellingsmeting.

De tweede ronde toont nog domeinoverschrijdingen van het patiëntmodel bij
grote maaltijden en lage glucoses bij gevoeligheidsafwijkingen. Deze grenzen
zijn niet uitgeschakeld om een groen resultaat te krijgen. Daarmee is de
onderzoeksmodule bruikbaar om fouten te vinden, maar het algoritme **niet
vrijgegeven als betrouwbare of veilige pomp**.

Volgende inhoudelijke eisen zijn een onderbouwd toepassingsgebied buiten het
lokale werkpunt, gevalideerde onzekerheidsgrenzen en een onafhankelijke
schatting van actieve insuline bij koude start. Een maaltijdschatter alleen
lost deze problemen niet op.

## Zelf draaien

### Sensoruitbreiding en diagnostische ronde v3

`ResearchMPCConfig(sensor_tau_minutes=5, noise_ar1_phi=.5)` voegt optioneel
twee schattingstoestanden toe: interstitiële glucose en gecorreleerde meetruis.
De plant en MPC houden hun tien toestanden; de regelaar gebruikt de geschatte
bloedglucose en de bijbehorende marginale covariantie, niet rechtstreeks de
CGM-toestand. Standaard blijven beide uitbreidingen uit voor vergelijking.

Het sensormodel gebruikt `dG_isf/dt = (G_bloed - G_isf)/tau`. De ruis volgt
een stationair Ornstein–Uhlenbeck-model met `phi(dt) = phi_5^(dt/5)` en
innovatievariantie `sigma² * (1 - phi(dt)²)`. Zo blijft de ruisvariantie
consistent bij gedeeltelijke tijdstappen. De overgang wordt met een
matrixexponentiaal berekend. Fysiologische procesruis blijft de bestaande
discrete benadering `Q * dt`; dit is geen exacte continue diffusiediscretisatie.

De SDK-sensor houdt bloedglucose per interval constant voor zijn update.
Het schattingsmodel laat bloedglucose binnen het interval veranderen.
Die benaderingen zijn niet identiek. Expliciete transportvertraging, drift,
bias, compressiefouten en onbekende insuline vóór de start worden niet
door deze uitbreiding opgelost. Bij koude start wordt nog steeds een
nominale basale insulinetoestand aangenomen; CGM kan dat niet bevestigen.

De derde ronde bevat 90 runs: drie reeds onderzochte profielen (ISF 50/60/70),
vijf omstandigheden en twee nieuwe ruiszaden, met drie sensorvarianten.
Protocol, broncode en instellingen zijn vóór uitvoering opgeslagen.
De gemiddelde RMSE op de gemeenschappelijke waargenomen tijdstippen is
8,506 mg/dL zonder uitbreiding, 7,817 met alleen vertraging en 8,432 met
vertraging plus gecorreleerde ruis. Dit zijn beschrijvende resultaten,
zonder patiëntpopulatie-inferentie.

Elke variant heeft één domein-afbreking en twee voltooide runs onder
54 mg/dL. Alle drie gevallen horen bij een onaangekondigde maaltijd van
60 gram. De betere schatting ondersteunt dus **geen veiligheidsverbetering**.
Ronde v3 heeft andere omstandigheden dan v2; hun ruwe gemiddelden mogen
niet rechtstreeks als vooruitgang worden geïnterpreteerd.

Snapshots gebruiken nu schema `research_meal_mpc_v2` en een variabele
schattingsdimensie (10, 11 of 12). Oudere snapshots worden expliciet
geweigerd. Voor herhaling van oudere banken staat de toenmalige broncode
bij hun resultaten onder `frozen_sdk`.

```sh
python tools/analysis/benchmark_mpc_sensor_ablation.py --output results/nieuwe_sensor_bank
```

Resultaten en onafhankelijke herberekening:
`results/research_meal_mpc_20261020/benchmark_sensor_v3/` en
`results/research_meal_mpc_20261020/audit_sensor_v3.py`.

```sh
python examples/research_meal_mpc_demo.py --minutes 360
python -m pytest tests/core/test_meal_observer.py tests/algorithm/test_research_meal_mpc.py
python tools/analysis/benchmark_research_meal_mpc.py --output results/nieuwe_maaltijd_mpc_bank
```

Een bankmap moet nieuw zijn; bestaande meetresultaten worden niet overschreven.
De JSON-snapshot van de regelaar bewaart modelidentiteit, configuratie,
schatting, covariantie, bevestigde afgifte en optimalisatiestartpunt.

## Methodenbronnen

- [Multiple-model probabilistische regeling en onzekerheid bij onbekende maaltijden](https://pmc.ncbi.nlm.nih.gov/articles/PMC4201242/).
- [Verstoringdetectie en afzonderlijke veiligheidsmodule](https://pmc.ncbi.nlm.nih.gov/articles/PMC8875044/).
- [SciPy discrete Riccati-oplosser](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_discrete_are.html).
- [Waarom terminale gewichten alleen geen begrensde stabiliteit garanderen](https://www.mathworks.com/help/mpc/ug/using-terminal-penalty-to-provide-lqr-performance.html).

Deze bronnen motiveren de architectuur; ze valideren deze implementatie niet.
