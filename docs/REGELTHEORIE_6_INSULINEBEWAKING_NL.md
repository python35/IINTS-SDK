# Onafhankelijke insulinebewaking voor onderzoek

Deze uitbreiding is optioneel in `ResearchMealMPC`. Ze is niet bedoeld voor
werkelijke pompaansturing en vormt geen klinisch veiligheidsbewijs.

## Eerst meten wat er misgaat

Vier eerdere runs met ISF 70, een onaangekondigde maaltijd van 60 gram en
ruiszaden 811/1297 zijn opnieuw doorgerekend met hun opgeslagen CGM en
bevestigde afgiften. De laatste verhoogde afgifte ligt op minuut 245-250;
de eerste glucose onder 70 mg/dL volgt op minuut 345-350. Van minuut 120
tot 300 is 5,38-5,54 eenheid afgegeven. De minima zijn 49,59-53,61 mg/dL.

De insulinedepots van de waarnemer verschillen hoogstens 0,030 eenheid van
een afzonderlijke reconstructie met hetzelfde kinetische model en de echte
afgiften. De hypothese dat de schatter deze insuline simpelweg vergeet
wordt dus niet ondersteund. De combinatie van cumulatieve afgifte, vertraagde
werking en modelafwijkingen verdient een aparte controle. Deze tijdsrelatie
alleen bewijst de precieze causale bijdrage van elk onderdeel niet.

Reproduceerbare diagnose: `results/history_guard_20261020/diagnose.py`.
De analyse gebruikt werkelijke virtuele glucose als beoordelingsreferentie;
de regelaar leest die verborgen toestand niet.

## Afzonderlijk afgifteregister

`InsulinActionLedger` krijgt alleen bevestigde afgifte en intervalduur.
CGM, maaltijdschatting en voorgestelde maar niet afgegeven doses wijzigen
dit register niet. De afgifte wordt als uniform over het interval gemodelleerd.
Een onverwacht grotere werkelijke afgifte wordt eveneens opgenomen.

Per tijdconstante tau zijn er drie positieve compartimenten, in eenheden:

```
dz1/dt = u - z1/tau
dz2/dt = (z1-z2)/tau
dz3/dt = (z2-z3)/tau
```

Hier is `u` de bevestigde afgiftesnelheid in eenheden per minuut. Een impuls
van een eenheid heeft resterende werking
`exp(-t/tau) * (1 + t/tau + (t/tau)^2/2)` en een niet-negatieve
werkingsdichtheid met integraal een. De exacte intervalovergang wordt met
een matrixexponentiaal berekend en afzonderlijk vergeleken met DOP853 en
numerieke convolutie.

De drie tau-aannames zijn 40, 60 en 90 minuten. De gemiddelde werkingstijden
van deze Erlang-3-kernen zijn daarmee 120, 180 en 270 minuten; tau is dus
uitdrukkelijk niet de totale werkingsduur. De staarten zijn oneindig.
Deze aannames zijn geen gevalideerde patiëntspecifieke farmacodynamiek.

Een voortdurend basale afgifte heeft per compartiment een evenwicht
`basaal * tau / 60`. Het verschil met dit referentie-evenwicht geeft netto
resterende werking. Voor de bewaking nemen we de grootste positieve waarde
over de drie kernen. Een basaaltekort geeft geen krediet voor extra afgifte.

## Conditioneel dosisbudget

De onderwaarde voor glucose is de kleinste van CGM en geschatte bloedglucose,
minus de ingestelde ruismarge. Dit is geen gekalibreerd betrouwbaarheidsinterval.
Het budget is:

```
budget = max(0, (glucose_onderwaarde - glucosevloer) / ISF_bovengrens
                - grootste_positieve_netto_resterende_werking)
afgiftevoorstel = min(voorstel_na_bestaande_filter, budget)
```

De proef gebruikt ISF-bovengrens 75 mg/dL per eenheid, glucosevloer 80 mg/dL
en marge 16 mg/dL. Ook dit zijn vastgelegde onderzoeksinstellingen, geen
doseringsadvies. Het model veronderstelt een lineair verband tussen netto
insulinewerking en glucose; bij verkeerde gevoeligheid, basaalreferentie,
werkingsvorm, inspanning of andere fysiologie kan dat verband falen.
De filter kan meer hoge glucose veroorzaken. Dat wordt expliciet getoetst.

De budgetcontrole staat na de bestaande scenariofilter en kan uitsluitend
de eerste dosis verlagen. Het optimizer-KKT-certificaat geldt nog steeds
alleen voor het plan vóór beide controles.

De regelaar geeft het budget ook als `delivery_ceiling_units` mee aan de
simulator. `PumpModel.deliver(..., ceiling_units=...)` combineert die grens
met de vaste pompgrens, rondt de grens naar beneden op het stappenraster
en handhaaft haar na de gesimuleerde afgifteruis. Ook het pad voor een
handmatige override behoudt deze grens. Zonder optionele grens blijft de
bestaande aanroep met twee argumenten werken. Een aangepaste pomp die met
deze regelaar wordt gebruikt moet de nieuwe optionele parameter ondersteunen.
Dit is een contract van het virtuele pompmodel, geen hardwaregarantie.

## Opstarten en hervatten

Zonder bekende voorgeschiedenis is het insulinebudget onbekend. Het algoritme
geeft dan `unknown_insulin_history_suspend`; later ontvangen afgiften maken
de ontbrekende eerdere geschiedenis niet automatisch bekend. Dit is een
expliciete onderzoeksblokkade, geen veilige klinische terugvalstrategie.

In de simulatie kan men uitdrukkelijk `history_known_basal=True` instellen:
de virtuele patiënt is dan verondersteld op basaal evenwicht te zijn gestart.
Dat is een aanname, geen verificatie door CGM. Voor hervatten bewaart schema
`research_meal_mpc_v3` het register, de bevestigde hoeveelheid, verstreken
intervallen en tijdsoorsprong. Oudere snapshots worden geweigerd; oude
experimenten houden hun bevroren broncode.

```python
config = ResearchMPCConfig(
    sensor_tau_minutes=5,
    history_guard_enabled=True,
    history_known_basal=True,  # alleen bij expliciet bekende startsituatie
)
```

## Vooraf vastgelegde vergelijking

De eerste vergelijking (v4) bevat 100 runs met en zonder budget.
Profielen 45/55/65/75 en ruiszaden 1733/2089 zijn nieuw; ISF 70 is regressie.
Vijf omstandigheden omvatten vasten, aangekondigde 30 gram, onaangekondigde
30/60 gram en een 30-gramproef met sensor-/pompuitval. De regelaar blijft
nominaal op ISF 50; er is geen toegang tot de werkelijke profielinstellingen.

Broncode, configuratie en protocol worden vóór de eerste run bewaard.
Nieuwe profielen en regressie worden apart gerapporteerd. Vier beschrijvende
engineeringcriteria zijn vooraf vastgelegd: geen toename van samengestelde
mislukkingen, minder voltooide runs onder 54 mg/dL, maximaal vijf procentpunt
TIR-ondergrensverlies en maximaal vijf procentpunt extra tijd boven 250 mg/dL.
Afbrekingen blijven mislukkingen. Voor hoge glucose worden onder- en
bovengrenzen gerapporteerd; ontbrekende tijd betekent niet afwezigheid van
hoge glucose. De hoge-glucosepoort gebruikt conservatief de bovengrens van
de nieuwe arm minus de ondergrens van de referentie.

De nacontrole van v4 vond 307 intervallen waarin de werkelijke virtuele
afgifte door pompafronding boven het voorgestelde budget kwam, maximaal
0,0049975 eenheid. Die ronde blijft met haar bevroren broncode bewaard.
Daarna is de budgetgrens tot de pomp doorgetrokken. De vervolgvergelijking
v5 gebruikt opnieuw 100 runs, nu met profielen 47/57/67/73 en zaden
2333/2677; ISF 70 blijft regressie. De vier engineeringcriteria zijn
ongewijzigd. De audit controleert in v5 ook iedere werkelijke afgifte op
overschrijding van het budget. De huidige benchmarkopdracht draait v5.

### Uitkomst van v5

In de definitieve 100-runvergelijking zijn per variant 49 van de 50 runs
voltooid en is één run op het patiëntmodeldomein afgebroken. Het aantal
voltooide runs onder 54 mg/dL daalt van drie naar nul. De gemiddelde
TIR-ondergrens stijgt van 83,958% naar 86,250%. De laagste waargenomen
glucose verandert van 46,713 naar 76,507 mg/dL. De conditionele vloer van
80 mg/dL is dus ook hier geen gegarandeerde grens.

Op de vier nieuwe profielen stijgt de TIR-ondergrens met 1,580 procentpunt.
De conservatieve bovengrens voor extra hoge glucose is 2,066 procentpunt,
onder de vooraf vastgelegde limiet van vijf. Alle vier poorten worden
in deze ronde behaald. Er zijn nul werkelijke afgiften boven het budget.
De 14.170 opgeslagen tijdstappen en 200 trace-/eindpunthashes zijn
afzonderlijk gecontroleerd. Broncode en protocol staan bij
`results/history_guard_20261020/benchmark_v5/`.

De gerichte tests omvatten 154 geslaagde tests en één overgeslagen test
wegens ontbrekende torch. Er is geen nieuwe volledige repositorysuite
gedraaid. De oude 25 repositoryfouten zijn hiermee niet als opgelost aangemerkt.

Zaden zijn geen onafhankelijke patiënten. Ook een geslaagde engineeringpoort
levert geen klinische of universele veiligheidsgarantie.

```sh
python tools/analysis/benchmark_mpc_history_guard.py --output results/nieuwe_insulinebank
python -m pytest tests/core/test_insulin_history.py tests/algorithm/test_research_meal_mpc.py
```

## Architectuurbronnen

- [Loop: voorspelling met resterende insulinewerking](https://loopkit.github.io/loopdocs/operation/algorithm/prediction/).
- [OpenAPS Reference Design: pompgeschiedenis en netto insulinewerking](https://openaps.org/reference-design/).

Deze primaire projectdocumentatie motiveert het afzonderlijk bijhouden van
werkelijke afgiften en resterende werking. Ze onderbouwt niet onze specifieke
Erlang-3-kernen, gekozen grenzen of de veiligheid van deze SDK-uitbreiding.
