# Regeltheorie, deel 4: de beperking in het probleem

*Onderzoek en onderwijs. Geen klinisch gebruik, geen medisch hulpmiddel.*

Deel 3 eindigde met een grens: de optimale terugkoppeling beschrijft de lus
alleen zolang het gecommandeerde debiet niet-negatief blijft, en bij een
agressieve afstemming is dat een strook van twee mg/dL rond het doel. Dit deel
zet de beperking **in** het probleem in plaats van ernaast.

## 1. Het programma

Over een horizon van $N$ stappen geeft het gereduceerde model
$y = \Phi x_0 + \Gamma u$, met $\Phi$ de vrije respons en $\Gamma$ de
benedendriehoekse Toeplitz-matrix van stapresponsies. Invullen in

$$J(u) = (y-r)^\top Q_y (y-r) + (u-u_s)^\top R_u (u-u_s)$$

levert $J(u) = \tfrac12 u^\top H u + f^\top u + \text{c}$ met
$H = 2(\Gamma^\top Q_y \Gamma + R_u)$.

Geverifieerd tegen directe simulatie: de voorspelling via $\Phi$ en $\Gamma$
wijkt **7.1·10⁻¹⁵ mg/dL** af van stap-voor-stap doorrekenen.

## 2. Waarom er precies één antwoord is

$\Gamma^\top Q_y \Gamma$ is positief semidefiniet voor elke horizon, en $R_u$
is een positief veelvoud van de eenheidsmatrix zodra insuline een prijs heeft.
De som is dus **positief definiet**, $J$ is strikt convex, en over de convexe
toegestane doos is er precies één minimum.

Dat is geen stijlkwestie. Het betekent dat de dosis niet afhangt van het
startpunt, van een lijnzoekprocedure, of van hoe lang de oplosser mocht
rekenen. De test start de oplosser op zes willekeurige punten in de doos en
eist dat alle antwoorden tot op 10⁻⁶ samenvallen. Dat is het concrete verschil
met de sequentiële zoektocht die de bestaande MPC op het niet-lineaire model
uitvoert.

## 3. De beperking zelf

De beslisvariabele is de afwijking van basaal in mE/min, dus een pomp die niet
minder dan niets kan geven en niet meer dan $u_{\max}$ legt per stap op

$$-\text{basaal} \le u_k \le u_{\max} - \text{basaal}.$$

Dat zijn **doos**-beperkingen: scheidbaar, één per variabele. Daardoor is
cyclische coördinaatafdaling met exacte minimalisatie per coördinaat
voldoende — convergent op een strikt convexe kwadratische functie over een
doos — en is elke stap een deling door $H_{ii} > 0$. Nergens een matrixinverse.

En hier gebeurt iets wat het vermelden waard is: bij 50 mg/dL onder het doel
zet de oplossing de eerste stap **exact** op de ondergrens, dus de pomp precies
op nul. Pompstop is hier geen regel die erbovenop ligt, maar de uitkomst van
het probleem.

## 4. Het certificaat

Een teruggegeven vector wordt niet vertrouwd omdat de lus stopte. Voor een
doosbeperkt probleem luiden de eerste-orde voorwaarden exact

$$u = \Pi_{[l,h]}\bigl(u - \nabla J(u)\bigr),$$

dus het verschil tussen beide zijden is nul dan en slechts dan als $u$ optimaal
is. Elke dosis komt met dat getal mee. Over de volledige gesloten-lussimulatie
van acht uur was de grootste rest **2.4·10⁻⁸**.

## 5. De horizoneis

Hoeveel van de uiteindelijke werking van een aanhoudend debiet ziet de regelaar
binnen zijn horizon? De som van de laatste rij van $\Gamma$, gedeeld door de
DC-versterking:

| Horizon | Zichtbaar deel |
|---|---|
| 1 uur | **0.4 %** |
| 2 uur | 2.0 % |
| 4 uur | 9.1 % |
| 6 uur | 18.7 % |
| 8 uur | 28.7 % |
| 12 uur | 46.7 % |
| 24 uur | 78.9 % |
| 48 uur | 96.8 % |

De traagste pool is 768 minuten; een horizon van een uur is 0.08 tijdconstante.
**De bestaande MPC in de SDK staat standaard op `prediction_horizon_mins = 60`
en ziet dus 0.4 % van wat insuline uiteindelijk doet.** Een regelaar die bijna
niets van het effect van zijn eigen actie ziet, wordt ongeduldig: hij blijft
doseren omdat de glucose binnen zijn blikveld nauwelijks beweegt.

De wiskundig juiste remedie is geen langere horizon maar een **eindkost**. Met
de oneindig-horizon Riccati-matrix $P$ uit deel 3 als straf op de eindtoestand
is het eindige probleem gelijk aan het oneindige, zolang de beperkingen aan het
staarteinde niet actief zijn. $P$ is dus niet een extra afstelling maar precies
de ontbrekende informatie over wat ná de horizon gebeurt. De eindkost laat de
Hessiaan positief definiet — getest — en verandert de eerste dosis
aantoonbaar, want anders zou hij niets doen.

## 6. De gesloten lus op de niet-lineaire patiënt

Gekalibreerde Hovorka-patiënt, ISF 50, basaal 0.8 E/u, doel 120 mg/dL, acht uur,
**onaangekondigde** maaltijd van 60 g op minuut 60. De regelaar ziet alleen
CGM; de maaltijd wordt niet gemeld.

| Regelaar | min | max | gem | in bereik | onder 70 | insuline |
|---|---|---|---|---|---|---|
| afgeleid, $r=100$ | 58.5 | 284.9 | 133.4 | 51.0 % | 22.9 % | 10.70 E |
| afgeleid, $r=1000$ | **74.7** | 303.7 | — | 65.6 % | **0.0 %** | 9.68 E |
| meegeleverde PID | 21.5 | 216.2 | 133.3 | 62.9 % | 14.3 % | **65.44 E** |
| alleen basaal | 120.0 | 337.4 | 260.0 | 17.7 % | 0.0 % | 6.40 E |

Drie dingen staan hier.

**Ten eerste**: op een dag zonder maaltijd houdt de afgeleide regelaar over 24
uur minimum, maximum én gemiddelde op **exact 120.0 mg/dL**, met exact 19.20 E
— precies het basaal. De stationaire eigenschap uit deel 3 geldt dus ook op de
niet-lineaire patiënt, niet alleen op het model waarop hij is afgeleid.

**Ten tweede**: de onderschrijding na een onaangekondigde maaltijd is géén
structureel gebrek maar een prijskwestie. Bij $r = 1000$ verdwijnt alles onder
70 mg/dL en wordt het bereik beter (65.6 % tegen 51.0 %), tegen een hogere piek
(303.7 tegen 284.9). De tijd-in-bereik is niet monotoon in het gewicht, omdat
die maat twee verschillende fouten optelt; het minimum is hier de zuivere maat.
Merk op dat $r = 1000$ in deel 3 hoorde bij een dominante tijdconstante van 122
minuten — traag, en precies zoals echte hybride gesloten lussen zich gedragen.

**Ten derde, en dat is een defect**: de meegeleverde PID geeft in minder dan
drie uur **65.44 E** — zes keer de dagdosis van de patiënt — en drijft de
glucose naar 21.5 mg/dL, onder het aangegeven domein van het patiëntmodel, zodat
de simulatie op minuut 175 afbreekt. Dit is gemeten met de dosis uit
`predict_insulin` omgerekend naar een debiet over de stap van vijf minuten; met
die lezing is de afstelling van deze regelaar niet verdedigbaar. Opgenomen in
het defectregister.

## 7. Wat nog niet klopt

De beperking zit nu in het probleem, maar de **storing** nog niet. Een maaltijd
is geen constante storing: het integrerende storingsmodel uit deel 3 veronder-
stelt een stap, terwijl een maaltijd een voorbijgaande puls met een eigen
absorptievorm is. Dat de onderschrijding met een hogere insulineprijs verdwijnt,
betekent alleen dat een voorzichtige regelaar minder schade doet met een
verkeerd storingsmodel — niet dat het model klopt.

Dat is dezelfde bevinding als in de AZT1D-reeks, nu aan de regelkant: niet-
geregistreerde maaltijden waren daar ook de grootste foutenbron. Hetzelfde
fysieke feit — maaltijden zijn groot, voorbijgaand en vaak niet gemeld — breekt
zowel de voorspelling als de regeling.

Volgende stappen, in volgorde van wiskundige opbrengst:

1. **Een storingsmodel met de juiste vorm**: twee extra toestanden met de
   maagontledigings- en absorptietijdconstanten in plaats van één integrator,
   zodat de schatter een puls als puls herkent.
2. **Voorwaartse koppeling bij aankondiging**: een gemelde maaltijd hoort niet
   door de schatter maar rechtstreeks in de voorspelling.
3. **Een onderschrijdingscertificaat**: met $u \ge 0$ als enige actuator en een
   bekende insuline-aan-boord is de slechtst mogelijke onderschrijding te
   begrenzen. Dat is een bewijs, geen bewakingsdrempel.
4. **Inpassen als `InsulinAlgorithm`**, zodat de regelaar in dezelfde
   vergelijkingsopstelling draait als de bestaande PID, MPC en hybride.

## 8. Herhaalbaarheid

```
pytest tests/core/test_mpc_qp.py tests/core/test_synthesis.py \
       tests/core/test_transfer_function.py tests/core/test_linear_plant.py
```

Module: `src/iints/core/control/mpc_qp.py`. Zeventien tests voor dit deel,
vijfenveertig over de vier delen samen.
