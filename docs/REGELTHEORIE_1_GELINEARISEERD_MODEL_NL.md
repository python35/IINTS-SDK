# Regeltheorie, deel 1: het gelineariseerde model

*Onderzoek en onderwijs. Geen klinisch gebruik, geen medisch hulpmiddel.*

Dit is het eerste deel van een reeks die toewerkt naar een pompalgoritme
waarvan elk getal uit een afleiding komt in plaats van uit een afstelsessie.
De SDK heeft al een PID, een MPC en een Control-IQ-emulatie, maar geen van
drieën doet een uitspraak die je kunt narekenen: de PID heeft gains, de MPC
geeft een niet-lineaire simulatie aan een numerieke optimalisator. Beide kunnen
werken en beide kunnen onopgemerkt onzin doen.

Regeltheorie kan dat wel, maar alleen op een **lineair model**. Dit deel leidt
dat model af en probeert het vervolgens onderuit te halen.

## 1. Het deelsysteem

Neem het regelrelevante deel van het Hovorka-model — geen maaltijd, geen
inspanning, geen stress, geen glucagon, geen transplantaat — met toestand

$$x = [Q_1,\; Q_2,\; S_1,\; S_2,\; I,\; x_1,\; x_2,\; x_3]$$

waarin $Q_1, Q_2$ de toegankelijke en langzame glucosemassa zijn (mg), $S_1,
S_2$ de subcutane insulinedepots (mE), $I$ plasma-insuline (mE/L) en $x_1, x_2,
x_3$ de drie insulinewerkingen. De ingang $u$ is de afgiftesnelheid in mE/min,
de uitgang $y$ is glucose in mg/dL:

$$
\begin{aligned}
\dot Q_1 &= -F_{01c}(Q_1) - F_R(Q_1) - x_1 Q_1 + k_{12} Q_2 + \mathrm{EGP}_0 (1 - x_3) \\
\dot Q_2 &= x_1 Q_1 - (k_{12} + x_2) Q_2 \\
\dot S_1 &= u - S_1 / t_{\max,I} \\
\dot S_2 &= (S_1 - S_2) / t_{\max,I} \\
\dot I &= S_2 / (t_{\max,I} V_I) - k_e I \\
\dot x_i &= -k_{a i} x_i + k_{b i} I \qquad i = 1,2,3 \\
y &= Q_1 / V_G
\end{aligned}
$$

Slechts twee termen zijn niet-lineair: de bilineaire producten $x_1 Q_1$ en
$x_2 Q_2$, plus de twee glucose-afhankelijke stromen. In elke andere ingang is
lineariseren dus **exact**, en dat is precies waarom het de moeite waard is.

## 2. De Jacobiaan

Rond een evenwicht $(Q_1^\circ, Q_2^\circ, \ldots, x_3^\circ)$:

| rij | afgeleiden |
|---|---|
| $\dot Q_1$ | $\partial/\partial Q_1 = -F_R'(Q_1) - x_1^\circ$, $\;\partial/\partial Q_2 = k_{12}$, $\;\partial/\partial x_1 = -Q_1^\circ$, $\;\partial/\partial x_3 = -\mathrm{EGP}_0$ |
| $\dot Q_2$ | $\partial/\partial Q_1 = x_1^\circ$, $\;\partial/\partial Q_2 = -(k_{12} + x_2^\circ)$, $\;\partial/\partial x_1 = Q_1^\circ$, $\;\partial/\partial x_2 = -Q_2^\circ$ |
| $\dot S_1$ | $-1/t_{\max,I}$ |
| $\dot S_2$ | $+1/t_{\max,I}$ op $S_1$, $-1/t_{\max,I}$ op $S_2$ |
| $\dot I$ | $1/(t_{\max,I} V_I)$ op $S_2$, $-k_e$ op $I$ |
| $\dot x_i$ | $k_{bi}$ op $I$, $-k_{ai}$ op $x_i$ |

met $B = e_{S_1}$ en $C = e_{Q_1} / V_G$.

Boven de knik bij 81 mg/dL is $F_{01c}$ constant, dus alleen de nierterm draagt
nog een glucose-afhankelijkheid bij. Die is een softplus, dus glad, en wordt
gedifferentieerd in plaats van verwaarloosd: $\partial F_R/\partial Q_1 = 0.003
\cdot \sigma(G)$ met $\sigma$ de logistische functie. **Onder** de knik is het
model niet differentieerbaar; `linearise()` weigert daar een matrix te
retourneren in plaats van er stil een verkeerde te geven.

## 3. Wat de structuur al zegt, vóór enig getal

**De insulineweg is een keten van eerste-orde vertragingen.** Twee depots, de
plasmapool en het werkingscompartiment: de overdrachtsfunctie van $u$ naar $y$
heeft daardoor **relatieve graad vijf** en geen eindige nulpunten uit die weg.
Geen enkele regelaar kan sneller werken dan die keten toelaat — dat is geen
afstelkwestie maar een eigenschap van de patiënt.

**De DC-versterking is de basaaldosisrespons.** Een blijvende verandering
$\Delta u$ verschuift de evenwichtsglucose met $-C A^{-1} B \,\Delta u$. Dat is
dezelfde grootheid die `measure_basal_dose_response` op het niet-lineaire model
meet, en dus is de afleiding **falsifieerbaar**.

De DC-versterking is overigens niet numeriek uitgerekend maar in gesloten vorm:
bij constante ingang geldt $S_1 = S_2 = u\, t_{\max,I}$, $I = u/(V_I k_e)$ en
$x_i = (k_{bi}/k_{ai}) I$, waarna de twee glucosetoestanden een 2×2-stelsel
vormen waarvan de inverse is uitgeschreven.

## 4. De toetsing

Drie onafhankelijke controles, elk gevoelig voor een andere fout. Patiënt: ISF
50, doel 120 mg/dL, basaal 0.8 E/u.

**De Jacobiaan tegen centrale differenties op de eigen rechterlid-functie.**
Grootste relatieve afwijking **1.0 · 10⁻¹⁰**, bij $\partial \dot Q_1/\partial
x_3$ (−202.86 afgeleid tegen −202.85999998 numeriek). Dat is de nauwkeurigheid
van het differentieschema zelf.

**Elke tijdconstante tegen de parameter waar hij vandaan komt.**

| Tijdconstante (min) | Herkomst |
|---|---|
| 768.0 | glucoseparen, traagste pool |
| 166.7 | $1/k_{a1}$ (transportwerking) |
| 55.0, 55.0 | $t_{\max,I}$, tweemaal: $S_1$ en $S_2$ |
| 33.3 | $1/k_{a3}$ (EGP-werking) |
| 16.7 | $1/k_{a2}$ (opnamewerking) |
| 10.3 | glucoseparen, snelste pool |
| 7.2 | $1/k_e$ (plasmaklaring) |

Zes van de acht polen zijn dus letterlijk gepubliceerde parameters.

**De DC-versterking tegen een kleine blijvende stap.** Afgeleid: **−639.2
mg/dL per E/u**.

| Stap (E/u) | Uren | Gemeten helling | Verhouding tot afgeleid |
|---|---|---|---|
| 0.005 | 160 | −634.7 | **0.993** |
| 0.010 | 160 | −629.8 | 0.985 |
| 0.020 | 160 | −619.3 | 0.969 |
| 0.050 | 160 | −585.8 | 0.917 |

De verhouding loopt naar 1 naarmate de stap kleiner wordt, precies zoals een
afgeleide hoort te doen.

> **Een meetfout van mijzelf, onderweg.** De eerste versie van deze toets
> gebruikte stappen van 0.1 tot 0.2 E/u, gezet over 40 uur, en kwam uit op een
> verhouding van **0.56**. Dat zag eruit als een fout in de afleiding. Het
> waren twee meetfouten tegelijk: de stappen lagen ver buiten het gebied waar
> een linearisatie iets belooft, én 40 uur is maar 3.1 tijdconstanten van de
> traagste pool van 768 minuten, dus de glucose was nog niet uitgetrild. Met
> 0.005 E/u over 160 uur (12.5 tijdconstanten) klopt het tot 0.7 %.

## 5. Het vertrouwensgebied

Hoe ver mag het lineaire model gebruikt worden? Afwijking tussen lineair en
niet-lineair over zes uur na een stap:

| Stap (E/u) | Grootste verschil |
|---|---|
| 0.05 | 0.14 mg/dL |
| 0.20 | 2.15 mg/dL |
| 0.50 | 28.17 mg/dL |

Voor een regelaar die per stap kleine correcties doet rond een werkpunt is dat
ruim voldoende. Voor een maaltijdbolus van enkele eenheden niet — daar hoort
of een hernieuwde linearisatie bij het nieuwe werkpunt, of een expliciet
niet-lineaire voorspelling.

## 6. Wat hierna komt

Met $(A, B, C)$ en een exacte nulde-orde-houddiscretisatie op de pompstap van
vijf minuten ligt het volgende vast en afleidbaar:

1. **Toestandsschatter.** De regelaar meet alleen glucose, niet $x_1$ of de
   depots. Een waarnemer met afleidbare polen hoort bij het probleem.
2. **Optimale terugkoppeling.** Een kwadratisch criterium geeft via de
   discrete Riccati-vergelijking een unieke oplossing, en daarmee gesloten-lus
   polen die je kunt opschrijven in plaats van afstellen.
3. **Beperkingen die echt bestaan.** $u \ge 0$ — een pomp kan geen insuline
   terugnemen — en $u \le u_{\max}$. Dat maakt het een convex kwadratisch
   programma met een unieke oplossing, in plaats van de SLSQP-zoektocht van de
   huidige MPC.
4. **Een veiligheidscertificaat.** Met alleen $u \ge 0$ als actuator is de
   slechtst mogelijke onderschrijding gegeven de actieve insuline te begrenzen.
   Dat is een bewijs, geen bewakingsregel.

## 7. Herhaalbaarheid

```
python verify_plant.py
pytest tests/core/test_linear_plant.py
```

Module: `src/iints/core/control/linear_plant.py`. Zeven tests in
`tests/core/test_linear_plant.py` proberen de afleiding te weerleggen,
waaronder de halfgroepidentiteit $e^{5A} = (e^{A})^5$ voor de discretisatie.

> **Omgevingsnoot.** Matrixproducten lopen in deze module via `np.einsum` en
> niet via `@`. Dat is wiskundig identiek, maar de BLAS-ingang waar `@`,
> `np.linalg.solve` en `np.polyfit` op steunen laadt niet in de sandbox waarin
> dit werk is gedaan (`VC_DELAYLOAD_PROC_NOT_FOUND`). De matrixexponent is om
> dezelfde reden met schaling-en-kwadrateren plus een Taylorreeks
> geïmplementeerd in plaats van met `scipy.linalg.expm`.
