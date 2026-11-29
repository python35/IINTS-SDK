# Remote Jetson vanuit de Tauri-app

Open **Remote Jetson** in de zijbalk. De app gebruikt dezelfde geregistreerde compute-nodes als `iints compute` en `iints experiment`, inclusief de bestaande SSH-configuratie. Wachtwoorden, tokens en SSH-opdrachten hoeven niet in de interface te worden ingevoerd.

1. Selecteer de geregistreerde node, bijvoorbeeld `jetson-orin-01`, en controleer de verbinding. Je ziet de echte CUDA/GPU- en TensorRT-status, vrije RAM en schijfruimte. Voeding, GPU-belasting en temperatuur zijn tijdgestempelde snapshots uit `tegrastats`; ontbrekende metingen worden als niet beschikbaar getoond.
2. Kies een experiment. **Quick synthetic baselines** voert Persistence/Ridge uit. De synthetische neurale studie traint GRU/TCN. OhioT1DM gebruikt uitsluitend een datasetalias die al op de worker geregistreerd staat. De edge-benchmark gebruikt de runtimes die werkelijk op de worker aanwezig zijn. Er worden geen lokale patiëntbestanden geüpload.
3. Stel seed, aantal synthetische proefpersonen en maximaal aantal trainingsepochen in. Druk op **Submit experiment**. De worker bevestigt een job-ID en beheert de uitvoering; de app mag daarna worden gesloten.
4. Selecteer een taak in de wachtrij om voortgang, status en de laatste 64 KiB van stdout/stderr te bekijken. Alleen lopende en wachtende taken kunnen worden geannuleerd. Controleer na een verbindingsfout eerst de wachtrij voordat je opnieuw indient: een aanvraag kan op de server al geaccepteerd zijn.
5. Bij een geslaagde taak wordt **Download & open verified results** beschikbaar. Kies een lokale map. De app downloadt eerst naar een tijdelijke quarantainemap, vergelijkt de manifestchecksum met die van de remote job en controleert bestandschecksums, groottes en volledigheid. Alleen een geslaagde controle opent de studie in **Forecasting lab**, met de bestaande grafieken, tabellen en 12-punts CGM-sandbox.

**Refresh jobs & readings** ververst handmatig. De optionele automatische verversing loopt iedere 30 seconden nadat een aanvraag klaar is, alleen zolang het remote scherm openstaat. Aanvragen overlappen elkaar niet. Bij een verbindingsfout verdwijnen oude hardwaremetingen en worden acties op oude taken geblokkeerd.

## Lokale uitvoering en controles

De lokale Windows-build kan worden gestart met `output/remote-jetson-ui-20261129/Start-Remote-Workbench.cmd`. Deze gebruikt de bestaande `.venv-stress`-omgeving met PyTorch en de huidige SDK-bronmap. Dit is een lokale debugbuild; een nieuwe installer is hiermee niet gepubliceerd.

De bestaande Jetson-verbinding is werkelijk gelezen via SSH, inclusief CUDA, TensorRT en `tegrastats`. De bestaande synthetische studie `job-20261129T135658Z-70730b1c` is opgehaald met 31 geverifieerde bestanden. Vier modellen, zes samenvattingsrijen en vier edge-resultaten zijn ingelezen; de vier modellen zijn vervolgens lokaal op hetzelfde 12-punts venster aangeroepen.

De eigen synthetische smoketest is ook vanuit de echte Tauri-GUI ingediend: `job-20261129T151026Z-7da343b6`, met twee synthetische proefpersonen. De worker voltooide deze taak; de app haalde de resultaten op, verifieerde ze en opende automatisch de baseline-studie met twee geregistreerde modellen in Forecasting lab.

Geautomatiseerde controles: 86 Python-desktoptests, vijf gedeelde compute-backendtests, 11 Rust-tests en vijf frontendcontroles, waaronder een nieuwe controle voor taakacties, foutafhandeling, nodewissels en geverifieerde imports. De studie-import wist ook oude grafieken, sandboxresultaten en edge-bundelpaden en negeert late antwoorden van een vorige studie. Logs en lokale testresultaten staan onder `output/remote-jetson-ui-20261129/`.

De gegevens blijven onderzoeksuitvoer. De remote verbinding stuurt geen insulinepomp aan en bewijst geen klinische geschiktheid.
