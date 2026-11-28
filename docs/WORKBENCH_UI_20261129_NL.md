# Workbench-interface — 29 november 2026

De lokale Tauri-app heeft een herwerkte interface met een helderdere hoofdroute: Overview → New experiment → Results & insights → Reproducibility.

## Wat is aangepast

- Een rustiger startscherm met één primaire startactie, drie uitlegstappen en afzonderlijke blokken voor status, tools en recente experimenten.
- Kortere navigatielabels en schermbeschrijvingen. Specialistische functies staan onder **Advanced research**. Deze groep opent automatisch wanneer navigatie of een sneltoets zo'n functie selecteert.
- Een consistentere kleur-, ruimte- en typografieschaal, grotere knoppen en duidelijkere geselecteerde protocollen. Resultaatkaarten hebben grotere getallen en rustigere accenten.
- Subtiele schermovergangen van 260–340 ms, feedback bij hover/indrukken, een draaiende indicator tijdens uitvoeren en een activiteitslijn tijdens achtergrondwerk. De bestaande echte voortgangspercentages blijven leidend. De activiteitslijn drukt geen percentage uit.
- De Windows-voorkeur `prefers-reduced-motion` schakelt deze animaties en overgangen uit.
- Toetsenbordfocus gaat na navigatie naar de schermtitel. Ctrl+1…9 ondersteunt ook fysieke cijferrijtoetsen op AZERTY.
- De smalle indeling behoudt leesbare navigatielabels en een apart scrollbare zijbalk. Het standaardvenster is 1280 × 820 pixels; de minimale breedte blijft 720 pixels.

## Controle

Na feedback op de onderkant is het scrollgedrag aangepast: alleen het hoofdvenster met inhoud scrolt, de zijbalk vult de volledige hoogte en de compacte statusbalk blijft onderaan staan. Navigatie zet de scrollpositie van dit inhoudsvenster terug. De echte Windows-app is tot helemaal onderaan gescrold ter controle; `screenshots/studio-bottom-fixed.jpg` legt de uitkomst vast. De vier frontendcontroles en de native build/smokecheck zijn na deze correctie opnieuw geslaagd.

De echte Windows-app is opgebouwd en bekeken op het normale formaat en met een tijdelijke native testbuild van 820 pixels breed. Die tijdelijke configuratie is teruggezet naar het definitieve startformaat. De protocolkeuze en het uitklappen van Advanced research zijn interactief gecontroleerd.

De laatste desktopselectie heeft **60 geslaagde Python-tests** (`studio-final-tests.xml`). De vier frontendcontroles voor static, workflow, compartimenten en digital twin slagen. De workflowcontrole test nu ook het zichtbaar maken van een geavanceerde navigatiebestemming, toetsenbordfocus en de AZERTY-sneltoets. JavaScript-syntax, de native build en de executable-smokecheck slagen.

Dit betreft de interface en bijbehorende desktopcontroles. Het is geen nieuwe volledige wetenschappelijke validatie van de SDK. De animaties zijn kort en worden door CSS uitgevoerd; er is geen extra animatiebibliotheek of externe fontdownload toegevoegd.

## Openen en bewijs

Open `output/desktop-qa-20261128/Start-Workbench.cmd` om de verbeterde lokale versie te starten. Deze gebruikt de bestaande private Python-engine en de huidige SDK-bronmap. De appversie blijft 0.2.14: dit is een lokale debugbuild, geen gepubliceerde nieuwe release.

Build- en testlogs en de screenshots staan lokaal in `output/desktop-qa-20261128/`. Deze gegenereerde bestanden en de lokale executable worden niet naar GitHub gepusht. De gebruikershandleiding bevat de nieuwe navigatieroute; oudere documentatiescreenshots behouden hun eerdere labels.
