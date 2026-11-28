# Windows-desktopcontrole — 28 november 2026

De gepubliceerde Windows-beta 0.2.14 is opgehaald en gecontroleerd. Daarna is de huidige lokale werkboom gebouwd en getest als echte Tauri-app met WebView2 op dit systeem. SDK-versie: 1.5.37. De lokale werkboom bevat ook bestaande wijzigingen van de gebruiker; dit is geen schone kopie van de gepubliceerde release.

## Verbeteringen

- Een mislukt of nieuw CSV-verzoek wist oude grafieken, metrics, certificaatknoppen en de oude gereedmelding. De fout wordt zichtbaar in Results review. De oude beta kon na een ontbrekend bestand de vorige resultaten blijven tonen.
- Een leeg seedveld blokkeert uitvoeren en opslaan; expliciete seed 0 blijft geldig.
- Het forecasting-overzicht meldt de gecontroleerde runtime- en studiestatus. Het claimt niet langer vooraf dat ONNX gereed is.
- De duur van intervaldata omvat nu het laatste interval. Een run van 36 intervallen van vijf minuten toont 180 minuten in plaats van 175. Een gedeeltelijk eindinterval wordt meegenomen; ongeldige grenzen krijgen geen schijnbaar geldige duur. Oudere puntmetingen behouden hun bestaande tijdsinterpretatie.
- Het updatepaneel kan binnen de beschikbare kolombreedte blijven. De responsiviteitstest sluit aan op de ondersteunde minimale native vensterbreedte van 720 pixels en de bestaande smalle lay-out bij 860 pixels.
- Windows-testharnassen gebruiken geldige file-URI's, UTF-8 en stdin voor grote Node-invoer. De test voor externe bundelpaden vereist geen symlinkrechten meer; de afzonderlijke echte symlinktest blijft bestaan.

## Uitgevoerde controles

| Controle | Laatste resultaat |
| --- | --- |
| Python: Tauri-bridge, runbundels, evidencecontract, Python/JS wetenschapspariteit | 56 geslaagd, 1 overgeslagen |
| Python: desktop-app en intervalduur | 60 geslaagd |
| Rust native unittests | 10 geslaagd |
| Frontend: static, compartment, digital twin, workflow | Alle vier geslaagd |
| JavaScript syntax en native executable smokecheck | Geslaagd |
| Native Windows: starten, demo uitvoeren, resultaten laden, CSV-keuzedialoog, ontbrekend bestand en herstel, leeg seedveld, navigatie en Settings | Uitgevoerd |

De neurale bridgecontrole heeft werkelijk getraind en omvat GRU/TCN, robuustheidscontrole en edge-export/benchmark; Torch was beschikbaar. De enige overgeslagen test maakt een symlink aan: Windows weigerde dat met WinError 1314. De overige externe-padcontroles zijn wel uitgevoerd. De wetenschapspariteitstest vergelijkt onder meer 2.000 deterministisch gegenereerde glucoseparen tussen Python en JavaScript.

Dit is een desktopgerichte selectie, geen verklaring dat de volledige SDK-suite of alle externe integraties zijn gevalideerd. De CSV-contractgrade zegt niets over klinische geschiktheid. Niet alle lokale AI-modellen, externe portalen of hardwarekoppelingen zijn interactief getest.

## Zelf openen

Start `output/desktop-qa-20261128/Start-Workbench.cmd` vanuit de repository. Het bestand opent de lokale debugbuild en gebruikt de huidige SDK-broncode met de bestaande private Python-engine in `%USERPROFILE%\.iints-af\python-engine`. Laat die engine en de bronmap beschikbaar. De app is na de controle open blijven staan.

De build staat in `output/desktop-qa-20261128/target/debug/iints-af-tauri.exe`. Dit is een lokale debugbuild, geen nieuw ondertekend installatiepakket of gepubliceerde update. De gedownloade release-installer is eveneens niet ondertekend. Er is niets gecommit of gepusht in deze ronde.

De werkelijke repository staat in `C:\Users\runeb\Documents\IINTS\IINTS-SDK`. Een directory-junction herstelt de oude workspaceverwijzing `C:\Users\runeb\Documents\IINTS-SDK` naar die locatie. Rust en Visual Studio Build Tools zijn geïnstalleerd om de native build hier uit te voeren.

## Bewijs en herhalen

In `output/desktop-qa-20261128` staan JUnit-XML, testlogs, buildlogs, screenshots en `qa-manifest.json`. Eerdere logs met fouten zijn bewaard; de laatste Python-resultaten staan in `final-tests.xml` en `duration-final-tests.xml`.

```powershell
.venv-stress/Scripts/python.exe -m pytest tests/test_tauri_bridge.py tests/test_desktop_run_bundle.py tests/analysis/test_desktop_evidence_contract.py tests/analysis/test_desktop_science_parity.py -q --basetemp=output/desktop-qa-rerun/bridge
.venv-stress/Scripts/python.exe -m pytest tests/test_desktop_app.py tests/test_desktop_interval_duration.py -q --basetemp=output/desktop-qa-rerun/app
node apps/iints-tauri/scripts/check-workflow.mjs
& "$env:USERPROFILE/.cargo/bin/cargo.exe" test --locked --manifest-path apps/iints-tauri/src-tauri/Cargo.toml --target-dir output/desktop-qa-20261128/target
```

Sluit de native app voordat je haar executable opnieuw bouwt: Windows vergrendelt een draaiend programmabestand.
