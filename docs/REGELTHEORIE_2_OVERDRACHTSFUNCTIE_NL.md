# Regeltheorie, deel 2: wat er uit één meting te halen valt

*Onderzoek en onderwijs. Geen klinisch gebruik, geen medisch hulpmiddel.*

Deel 1 leverde een geverifieerd lineair model van acht toestanden. De volgende
stap zou een toestandsschatter zijn — de regelaar meet immers alleen glucose,
niet de depots of de insulinewerking. Maar vóór je een waarnemer ontwerpt hoort
één vraag beantwoord te worden: **valt die toestand überhaupt uit één meting te
reconstrueren?**

Het antwoord is formeel ja en praktisch nee, en dat verandert het hele ontwerp.

## 1. Waarneembaarheid: formeel ja

De waarneembaarheidsmatrix met rijen $C, CA, \ldots, CA^7$ heeft acht
singuliere waarden die allemaal van nul verschillen:

| | $\sigma_0$ | $\sigma_1$ | $\sigma_2$ | $\sigma_3$ | $\sigma_4$ | $\sigma_5$ | $\sigma_6$ | $\sigma_7$ |
|---|---|---|---|---|---|---|---|---|
| waarde | 1.21e2 | 3.14e0 | 8.93e-3 | 2.36e-3 | 1.47e-5 | 1.41e-8 | 2.54e-9 | 5.97e-10 |

Het paar $(A, C)$ is dus waarneembaar. Maar het conditiegetal is **2.0 · 10¹¹**,
en voor bestuurbaarheid is het nog slechter.

## 2. Dat is geen eenhedenprobleem

De eerste verdenking is dat de coördinaten slecht geschaald zijn: $Q_1$ is
1.3 · 10⁴ mg terwijl $x_2$ rond 4.4 · 10⁻³ ligt, zeven ordes verschil. Een
diagonale gelijkvormigheidstransformatie $A \mapsto T^{-1} A T$ laat de polen
ongemoeid en zou dat moeten oplossen.

Met de werkpuntgroottes als schaal:

| | vóór schaling | na schaling |
|---|---|---|
| conditie waarneembaarheid | 2.0 · 10¹¹ | **7.7 · 10⁹** |
| conditie bestuurbaarheid | ~3 · 10¹⁴ | 3.8 · 10¹⁰ |
| polen | — | **aantoonbaar ongewijzigd** |

Het helpt een factor dertig en daar houdt het op. De oorzaak is fysisch, niet
numeriek: de traagste mode is 768 minuten en de snelste 7.2, een verhouding van
107, en de waarneembaarheidsmatrix bevat $CA^7$, wat die verhouding tot ongeveer
10¹⁴ opblaast.

**Gevolg voor het ontwerp.** Je kunt geen acht toestanden reconstrueren uit één
CGM-signaal met een ruis van ongeveer ±10 mg/dL. Een regelaar die dat wél
pretendeert — en een achtstaats-Kalmanfilter pretendeert het — rekent met
toestanden die het meetsignaal niet draagt. De uitweg is geen betere
numeriek maar een kleiner model, en de structuur levert er een.

## 3. Het systeem is een cascade

Insuline komt niet rechtstreeks bij glucose, maar via een keten:

$$u \;\to\; S_1 \;\to\; S_2 \;\to\; I \;\to\; x_1, x_2, x_3 \;\to\; (Q_1, Q_2) \;\to\; y$$

Elke trap is eerste orde en levert dus precies één factor:

$$
\frac{S_1}{u} = \frac{1}{s + 1/t}, \quad
\frac{S_2}{S_1} = \frac{1/t}{s + 1/t}, \quad
\frac{I}{S_2} = \frac{1}{t V_I (s + k_e)}, \quad
\frac{x_i}{I} = \frac{k_{bi}}{s + k_{ai}}
$$

zodat

$$\frac{x_i(s)}{u(s)} = \frac{k_{bi}}{t V_I (s + 1/t)^2 (s + k_e)(s + k_{ai})}$$

Het glucosepaar is het enige blok dat geen scalaire vertraging is. Met
$M = \begin{pmatrix} a & b \\ c & d\end{pmatrix}$ geldt $(sI - M)q = f$ met

$$f_1 = -Q_1^\circ x_1 - \mathrm{EGP}_0 x_3, \qquad
  f_2 = Q_1^\circ x_1 - Q_2^\circ x_2$$

en de regel van Cramer geeft

$$Q_1(s) = \frac{(s-d) f_1 + b f_2}{(s-a)(s-d) - bc}$$

Delen door $V_G$ geeft $y(s)/u(s)$ als een veelterm­breuk **zonder ook maar één
matrixinverse**. Elke pool is óf een benoemde snelheidsconstante óf een wortel
van de 2×2-determinant.

## 4. De toetsing: twee onafhankelijke routes naar hetzelfde object

De gesloten vorm is afgeleid uit de cascade, niet uit het inverteren van
$sI - A$. Dat de twee overeenkomen is dus een echte controle.

| | Resultaat |
|---|---|
| relatieve graad | **5**, zoals de keten voorspelt |
| DC-versterking, gesloten vorm | −639.1766 mg/dL per E/u |
| DC-versterking, toestandsruimte | −639.1766 mg/dL per E/u |
| verschil | **0.000 · 10⁰** (machineprecisie) |
| polen | identiek tot 10⁻⁹ |
| stapantwoord over 12 u | hoogstens 0.19 mg/dL verschil |

Dat laatste verschil is níét een fout in de afleiding maar het verschil tussen
twee discretisaties: de toestandsruimte wordt exact met nulde-orde-houden
gediscretiseerd, de overdrachtsfunctie met de bilineaire (Tustin) transformatie.
Beide behouden de DC-versterking exact; hun tussenverloop verschilt licht.

## 5. Drie nulpunten, en waarom dat goed nieuws is

De teller heeft graad drie, met nulpunten op −0.00569, −0.0386 en −0.09128 per
minuut — tijdconstanten van 176, 26 en 11 minuten. Alle drie **reëel en in het
linkerhalfvlak**.

Dat is een inhoudelijke uitspraak, geen formaliteit. Een nulpunt in het
rechterhalfvlak (niet-minimumfase) zou betekenen dat de glucose eerst de
verkeerde kant op gaat bij een insulinecorrectie, en dat legt een harde
bovengrens op de haalbare bandbreedte, ongeacht de regelaar. Die grens is er
hier niet: wat de snelheid begrenst is uitsluitend de vertragingsketen.

De nulpunten komen precies daar vandaan waar de drie insulinewerkingen met
elkaar interfereren: $x_1$ werkt op het transport, $x_2$ op de opname uit het
langzame compartiment en $x_3$ onderdrukt de leverproductie. Zonder die drie
paden zou de teller een constante zijn.

## 6. Wat dit voor deel 3 vastlegt

1. **Ontwerp op een gereduceerd model, niet op acht toestanden.** De
   overdrachtsfunctie maakt de reductie expliciet toetsbaar: je kunt de fout
   tussen vol en gereduceerd model als functie van de frequentie uitrekenen in
   plaats van hopen.
2. **De vertragingsketen is de echte grens.** Vijf ordes relatieve graad en
   een insulinepiek op 55 minuten: elke uitspraak over "snel reageren" moet
   daartegen afgezet worden.
3. **Eén ingang, één uitgang.** Daardoor zijn alle matrixinversies in de
   Riccati-recursie scalaire delingen, en is een optimale terugkoppeling
   zonder lineaire-algebrabibliotheek uit te rekenen — wat in deze omgeving
   bovendien noodzaak is.

## 7. Herhaalbaarheid

```
pytest tests/core/test_transfer_function.py tests/core/test_linear_plant.py
```

Modules: `src/iints/core/control/linear_plant.py` en
`src/iints/core/control/transfer_function.py`. Vijftien tests, waaronder de
afrolhelling van de amplitude (moet −5 decaden per decade zijn boven de
snelste pool) en de gelijkheid van beide routes naar de DC-versterking.
