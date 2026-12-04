# Regeltheorie, deel 3: de optimale terugkoppeling

*Onderzoek en onderwijs. Geen klinisch gebruik, geen medisch hulpmiddel.*

Deel 1 leverde een geverifieerd lineair model, deel 2 liet zien dat acht
toestanden uit één CGM-signaal niet te reconstrueren zijn en gaf de
overdrachtsfunctie in gesloten vorm. Dit deel maakt er een regelaar van
waarvan de gesloten-lus eigenschappen **opgeschreven** kunnen worden.

## 1. Het gereduceerde model

Behoud de traagste polen en residualiseer de rest door $s = 0$ te zetten in hun
factoren. Dat behoudt $G(0)$ **exact** — het stationaire gedrag waar een
basaalregelaar van leeft — en gooit alleen het snelle detail weg dat een
vijfminutenmeting toch niet ziet.

| | Tijdconstanten (min) |
|---|---|
| behouden | 768, 166.7, 55 |
| weggelaten | 55, 33.3, 16.7, 10.3, 7.2 |
| DC-versterking vol | −639.18 mg/dL per E/u |
| DC-versterking gereduceerd | **−639.18**, identiek |

Het gereduceerde model wordt als cascade van drie eerste-orde vertragingen
opgeschreven, niet in begeleidende vorm, zodat elke toestand fysiek leesbaar
blijft: het is de uitgang van één vertraging.

## 2. Waar de storing wél en niet mag staan

Een regelaar op een nominaal model houdt een stationaire fout zodra de echte
patiënt ervan afwijkt — en dat doet hij altijd. Het middel is een integrerende
storing $d$ die binnenkomt waar de ingang binnenkomt:

$$\begin{pmatrix} x \\ d\end{pmatrix}_{k+1} =
\begin{pmatrix} A_d & B_d \\ 0 & 1\end{pmatrix}
\begin{pmatrix} x \\ d\end{pmatrix}_k +
\begin{pmatrix} B_d \\ 0\end{pmatrix} u_k$$

De verleiding is die uitbreiding ook in het kostencriterium te stoppen. **Dat
kan niet, en de reden is wiskundig.** De storingsrij van de ingangsmatrix is
nul — een storing is iets om te verklaren, niet iets wat de pomp mag duwen —
dus die mode is onbestuurbaar, en hij staat op $z = 1$, marginaal stabiel. Een
discrete Riccati-vergelijking heeft alleen een stabiliserende oplossing als haar
onbestuurbare modes asymptotisch stabiel zijn. Doe je het toch, dan divergeert
de recursie: 200 000 iteraties zonder convergentie. Dat is als test vastgelegd,
omdat het de voor de hand liggende fout is.

De juiste opzet scheidt de twee taken:

* de **regelaar** wordt op het nominale gereduceerde model ontworpen en geeft $K$;
* de **schatter** draait op het uitgebreide model en geeft $L$, zodat de
  schatting van $d$ opvangt welke constante afwijking de echte patiënt vertoont;
* een **doelberekening** vertaalt streefwaarde en $\hat d$ naar het paar
  $(x_s, u_s)$ dat die streefwaarde vasthoudt, en toegepast wordt
  $u = u_s - K(\hat x - x_s)$.

De stationaire fout is dan **exact** nul voor elke constante storing. Gemeten:
bij een storing van 2 mE/min geeft de doelberekening $u_s = -2.0$ mE/min, tot op
$10^{-12}$ — de storing wordt precies opgeheven, niet grotendeels.

## 3. Waarom er nergens een matrixinverse staat

De pomp heeft één ingang en de sensor één uitgang. In de recursie

$$P \leftarrow A^\top P A - A^\top P B\,(R + B^\top P B)^{-1} B^\top P A + Q$$

is de haak $R + B^\top P B$ een 1×1-matrix, dus een getal, en is de inverse een
deling. Het duale probleem voor de schatter is om dezelfde reden een deling.
De hele synthese heeft dus genoeg aan matrixproducten en scalaire rekenkunde —
wat hier bovendien noodzaak is, omdat de BLAS-ingang waar
`numpy.linalg.solve` op steunt in deze omgeving niet laadt.

## 4. Wat het gewicht doet

De gewichten staan in fysische eenheden: `glucose_weight` beprijst één mg/dL
afwijking, `insulin_weight` één E/u afwijking van basaal. Hun verhouding is dus
leesbaar: hoeveel mg/dL blijvende afwijking is één E/u extra insuline waard.

| `insulin_weight` | Spectraalstraal | Dominante $\tau$ (min) | Iteraties |
|---|---|---|---|
| 1 | 0.891 | 43.3 | 118 |
| 10 | 0.922 | 61.8 | 166 |
| 100 | 0.944 | 86.8 | 227 |
| 1000 | 0.960 | 122.0 | 324 |

De gesloten-lus tijdconstante is dus een **afleiding uit het criterium**, geen
afstelling: je noemt een prijs en krijgt een pool.

## 5. Het echte probleem: de pomp kan niets terugnemen

Een LQR gaat ervan uit dat de ingang beide kanten op mag. Een insulinepomp niet:
de totale afgifte kan niet onder nul, dus de correctie kan niet onder min het
basaal. Bij een basaal van 0.8 E/u is dat −13.33 mE/min.

Tot welke glucoseafwijking blijft de lineaire wet dan geldig?

| `insulin_weight` | Verzadigingsgrens | Eerste commando bij −40 mg/dL |
|---|---|---|
| 1 | **−2.2 mg/dL** | −241.7 mE/min (onmogelijk) |
| 10 | −9.3 mg/dL | −57.2 (onmogelijk) |
| 100 | −46.5 mg/dL | −11.5 (haalbaar) |
| 1000 | −278.2 mg/dL | −1.9 (haalbaar) |

Een agressieve afstemming verzadigt al **2.2 mg/dL onder het doel**. Daaronder
staat de pomp op nul, is de lus open en beschrijft de hele afleiding niets meer:
alleen de fysiologie brengt de glucose dan nog terug.

**Dat maakt het insulinegewicht een ontwerpeis in plaats van een knop.** Kies
het zó dat de verzadigingsgrens het afwijkingsbereik dekt waarover de lineaire
theorie geldig moet blijven. Wil je dat de wiskunde klopt tot 40 mg/dL onder
het doel, dan ligt het gewicht rond 100 vast en volgt daaruit een dominante
tijdconstante van 87 minuten — niet omdat dat prettig voelt, maar omdat sneller
betekent dat de aanname onder je ontwerp wegvalt.

Dat verklaart meteen waarom echte hybride gesloten lussen traag ogen. De
asymmetrie — insuline kan er alleen bij — dwingt een lage versterking af zodra
je eist dat het ontwerp aan de lage kant geldig blijft.

## 6. Wat hierna komt

1. **De beperking expliciet opnemen.** Met $u \ge 0$ en $u \le u_{\max}$ wordt
   het een convex kwadratisch programma met een unieke oplossing — in plaats
   van de SLSQP-zoektocht van de huidige MPC — en de verzadigingsgrens is dan
   geen geldigheidsgrens meer maar onderdeel van het probleem.
2. **Antiwindup.** Zodra de pomp verzadigt mag de schatter de storing niet
   blijven ophogen; dat is een afleidbare correctie, geen regel.
3. **Een onderschrijdingscertificaat.** Met alleen $u \ge 0$ als actuator en een
   bekende insuline-aan-boord is de slechtst mogelijke onderschrijding te
   begrenzen. Dat is een bewijs, geen bewakingsdrempel.
4. **Toetsen tegen de niet-lineaire patiënt**, en daarna tegen de bestaande PID
   en MPC, met dezelfde vooraf vastgelegde maat als de AZT1D-reeks.

## 7. Herhaalbaarheid

```
pytest tests/core/test_synthesis.py tests/core/test_transfer_function.py \
       tests/core/test_linear_plant.py
```

Module: `src/iints/core/control/synthesis.py`. Achtentwintig tests over de drie
delen, waaronder het terugsubstitueren van de Riccati-oplossing in haar eigen
vergelijking, de divergentie bij een storing in het criterium, en de
monotonie van de gesloten-lus tijdconstante in de insulineprijs.
