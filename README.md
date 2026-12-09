# TECH-DEMO 1: amplificarea mișcării cu FlowMag

Demonstrație locală pentru [articolul lui Pan, Geng și Owens](https://arxiv.org/abs/2311.17056). Folosește [U-Net-ul, checkpointul și secvența `twocats` ale autorilor](https://github.com/dangeng/flowmag). Nu necesită Colab.

**Pentru cine clonează proiectul:** începe cu [instalarea pe Windows](#refacerea-mediului-pe-windows). Poți consulta direct [graficul la 4×](./outputs/test_1px/trajectory_x4.png) și [rezultatele pe 100 de filmări](./outputs/reds100/holdout.json). Filmarea personală, videoclipurile generate, arhivele și ponderile nu sunt distribuite în Git; linkurile către aceste fișiere sunt pentru utilizare locală după rulare. Pentru testul cu mâna, folosește o filmare proprie.

- [Planul proiectului până la predare](./PLAN_PROIECT.md) — ce este gata, ce mai avem de implementat și cum verificăm proiectul final.
- [Planul pentru prezentarea din 10 decembrie](./PLAN_PREZENTARE.md) — pregătirea și scenariul demonstrației de mâine.

## Rulare în VS Code

Din terminalul PowerShell, în directorul proiectului:

```powershell
.\.venv\Scripts\python.exe demo.py --alpha 4 --output .\outputs\twocats_x4.mp4
.\.venv\Scripts\python.exe train_step.py
```

- [Comparația video](./outputs/twocats_x4.mp4): originalul este în stânga, iar predicția la 4× în dreapta. Cele 20 de cadre se redau la 30 fps; pentru inspecție, activează redarea în buclă. Factorul se referă la **deplasarea față de primul cadru**, nu la viteza de redare.
- [Pasul de antrenare](./train_step.py) folosește un decupaj din primul și ultimul cadru. Calculează `L_motion + 10 * L_color`, verifică separat gradientul din `L_motion` și face o actualizare Adam a generatorului. RAFT măsoară fluxul, dar parametrii și statisticile sale nu se modifică. [Raportul](./outputs/train_step.json) conține pierderile și rezultatele verificărilor. Testul nu salvează modelul actualizat și nu demonstrează o îmbunătățire a calității.
- Pentru alte date, [demo.py](./demo.py) acceptă `--frames` (director cu PNG-uri numerotate cu zerouri la început), `--fps`, `--alpha` (1–16) și `--output`. Valoarea 1 cere mișcarea originală, nu o copie exactă a pixelilor.

## Testul sintetic de 1 pixel

```powershell
.\.venv\Scripts\python.exe test_1px.py
```

Comanda generează 32 de cadre cu o oscilație orizontală de amplitudine 1 px, calibrează măsurarea pe intrare și evaluează checkpointul oficial. Urmărim prin corelație un petic de pe obiect și unul de pe fundal; RAFT nu este folosit la măsurare. Pe intrare am recuperat amplitudinea de **1,000 px**, cu eroare maximă de **0,025 px** pe traiectorie și fundal fix.

| Factor cerut | Amplitudine măsurată | Eroare absolută | Deplasare maximă a peticului de fundal |
|---|---:|---:|---:|
| 1× | 1,014 px | 0,014 px | 0,013 px |
| 4× | 3,077 px | 0,923 px | 0,037 px |
| 8× | 5,974 px | 2,026 px | 0,049 px |

Pe **această secvență**, modelul amplifică mișcarea, dar nu atinge țintele de 4 și 8 px. [Graficul la 4×](./outputs/test_1px/trajectory_x4.png), [tabelul numeric](./outputs/test_1px/summary.csv) și [traiectoriile pe cadre](./outputs/test_1px/trajectories.csv) se regenerează la fiecare rulare. În [directorul experimentului](./outputs/test_1px/) se păstrează și secvențele PNG fără compresie cu pierderi.

## Filmare reală: de la MP4 la comparație

Pentru un MP4 **cu rată de cadre constantă**, [prepare_video.py](./prepare_video.py) extrage toate cadrele, fără redimensionare, într-un director nou. `video.json` păstrează FPS-ul de redare, numărul de cadre și SHA-256 al sursei. [demo.py](./demo.py) citește FPS-ul automat. Pentru filmări de telefon cu rată variabilă, folosește `--cfr-fps 30` pentru reeșantionare după timpii sursei, fără încetinire; nu păstrăm sunetul.

```powershell
.\.venv\Scripts\python.exe prepare_video.py .\filmare.mp4 .\data\frames\filmare
.\.venv\Scripts\python.exe demo.py --frames .\data\frames\filmare --alpha 4 --output .\outputs\filmare_x4.mp4
```

### Datele folosite înainte de testul final

Am folosit **primele 120 de cadre consecutive** din fiecare clip original de pe [pagina MIT CSAIL, secțiunea Data](https://people.csail.mit.edu/mrub/evm/). Sursa: Wu et al., *Eulerian Video Magnification for Revealing Subtle Changes in the World*, SIGGRAPH 2012. Acestea sunt exemple de dezvoltare, nu rezultate amplificate și nu exemplele noastre de test final.

| Clip original | Rol în experimentul nostru | Rezultat |
|---|---|---|
| [Guitar](https://people.csail.mit.edu/mrub/evm/video/guitar.mp4) | Demo MP4 și ajustare | [Original / oficial 4×](./outputs/guitar_official_x4.mp4) |
| [Camera](https://people.csail.mit.edu/mrub/evm/video/camera.mp4) | Ajustare, împreună cu Guitar | Perechi fără etichete |
| [Subway](https://people.csail.mit.edu/mrub/evm/video/subway.mp4) | Doar validare și alegerea checkpointului | [Oficial 4×](./outputs/mit_finetune/subway_official_x4.mp4) · [Ajustat 4×](./outputs/mit_finetune/subway_adapted_x4.mp4) |

Pentru refacerea datelor **într-o instalare nouă** (directoarele de cadre existente nu sunt suprascrise):

```powershell
New-Item -ItemType Directory -Force .\data\raw | Out-Null
foreach ($clip in 'guitar', 'camera', 'subway') {
    curl.exe --fail --location --output ".\data\raw\$clip.mp4" "https://people.csail.mit.edu/mrub/evm/video/$clip.mp4"
    if ($LASTEXITCODE -ne 0) { throw "Descărcare eșuată: $clip" }
    .\.venv\Scripts\python.exe prepare_video.py ".\data\raw\$clip.mp4" ".\data\frames\$clip" --max-frames 120
    if ($LASTEXITCODE -ne 0) { throw "Extragere eșuată: $clip" }
}
.\.venv\Scripts\python.exe demo.py --frames .\data\frames\guitar --alpha 4 --output .\outputs\guitar_official_x4.mp4
```

### Ajustare și selecție pe validare

[finetune.py](./finetune.py) pornește din ponderile oficiale și actualizează doar generatorul: 48 de pași Adam, `lr=1e-5`, câte o pereche pe pas, decupaje comune de 192×192, factori 1×/2×/4×/8×, seed 42. RAFT și statisticile BatchNorm rămân fixe. La pasul 0 și apoi la fiecare 12 pași, folosim **aceleași patru perechi și decupaje** din `subway`, fiecare la toți cei patru factori. Alegem dintre cele patru checkpointuri ajustate după cea mai mică pierdere medie `L_motion + 10 × L_color`; raportăm separat scorul oficial de la pasul 0.

```powershell
# --out trebuie să fie un director nou; fără el, destinația este outputs\mit_finetune.
.\.venv\Scripts\python.exe finetune.py --out .\outputs\mit_repetitie
.\.venv\Scripts\python.exe demo.py --frames .\data\frames\subway --alpha 4 --checkpoint .\outputs\mit_repetitie\adapted.pth --output .\outputs\mit_repetitie\subway_adapted_x4.mp4
```

**Rularea verificată:** scorul de validare a fost **0,302256** pentru modelul oficial și **0,293798** pentru checkpointul ajustat selectat la pasul **48**. [Jurnalul complet](./outputs/mit_finetune/run.json) include perechile, decupajele, pierderile și identificatorii surselor. [Ponderile ajustate](./outputs/mit_finetune/adapted.pth) au fost reîncărcate într-un proces separat pentru inferență. Scorul mai mic pe acest clip de selecție **nu** dovedește o calitate vizuală mai bună sau generalizarea. Clipurile rezervate testului final (frunzele și degetul) nu au fost folosite pentru ajustare sau selecție.

## Testul final: oficial vs. ajustat

În fiecare video, **stânga = original, centru = model oficial, dreapta = model ajustat**. Primul cadru este referința comună. Ambele modele au rămas fixe, inclusiv la controlul 1×.

| Clip | Cadre de test | Rezultate sincronizate |
|---|---|---|
| Deget — filmare proprie | 335 la 30 fps, întreaga filmare de ~11,17 s, reeșantionată din rată variabilă | [1×](./outputs/test_final/deget_x1.mp4) · [4×](./outputs/test_final/deget_x4.mp4) · [8×](./outputs/test_final/deget_x8.mp4) |
| Frunze — [*Leaves in summer*, Joaquim Baeta](https://commons.wikimedia.org/wiki/File:Leaves_in_summer.webm), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 150 la 25 fps; extras de 6 s, redimensionat, fără sunet; rezultate amplificate cu FlowMag | [1×](./outputs/test_final/frunza_x1.mp4) · [4×](./outputs/test_final/frunza_x4.mp4) · [8×](./outputs/test_final/frunza_x8.mp4) |

**Observație vizuală:** în jur de 7,4 s în filmarea mâinii se văd dâre la conturul degetului în ambele predicții; la 8× sunt mai pronunțate. La frunze, în jur de 2 s apar și deformări în zonele luminoase de la margine. Nu avem o traiectorie reală etalon pentru aceste clipuri și nu rezultă un câștig vizual clar al ajustării.

**Control cantitativ:** la ținta de 4 px, pe aceeași secvență sintetică, modelul oficial a produs **3,077 px**, iar cel ajustat **3,054 px**. Ajustarea reduce deplasarea maximă a peticului de fundal de la **0,037 la 0,020 px**, dar nu reduce eroarea de amplitudine la 4× sau 8×. [Tabelul pentru toți factorii](./outputs/test_final/comparatie_1px.csv) · [configurația și amprentele fișierelor](./outputs/test_final/run.json).

Pentru reproducere (primele două comenzi se rulează numai dacă directoarele de cadre nu există):

```powershell
.\.venv\Scripts\python.exe prepare_video.py .\data\raw\test_final\deget.mp4 .\data\frames\test_final\deget --cfr-fps 30
.\.venv\Scripts\python.exe prepare_video.py .\data\raw\test_final\frunza.mp4 .\data\frames\test_final\frunza
.\.venv\Scripts\python.exe final_test.py
```

## Experiment extins: 2 vs. 100 de filmări reale

Sursa: [REDS — Seungjun Nah et al., CVPR Workshops 2019](https://seungjunnah.github.io/Datasets/reds.html), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Am folosit varianta autorilor `sharp_bicubic/X4`: secvențe video distribuite ca PNG-uri consecutive, la 320×180, 100 de cadre per secvență. Cele 100 de ID-uri de antrenare provin din subsetul oficial `train`. Din `val` am rezervat alte 4 secvențe pentru selecție și 6 pentru testul acestui experiment; nu folosim aceste 6 pentru alegerea ponderilor. [Lista exactă și amprentele arhivelor](./outputs/reds100/split.json).

**Comparație la buget egal:** 2 secvențe REDS vs. aceleași 2 plus încă 98 (nu pilotul MIT de 48 de pași). Am pornit de fiecare dată de la modelul oficial: 300 de actualizări Adam, seed 42, `lr=1e-5`, decupaje 160×160, interval de 1–2 cadre, aceleași coordonate și aceiași factori 1/2/4/8. La fiecare 100 de pași evaluăm aceleași patru perechi per clip de validare la fiecare factor. În ambele brațe, validarea a selectat pasul **200**. Checkpointul cu 100 de secvențe văzuse atunci toate cele 100 **de două ori**. RAFT a rămas fix.

| Model | Pierdere medie pe 4 clipuri de validare | Pierdere medie pe 6 clipuri de test | Amplitudine la ținta sintetică de 4 px |
|---|---:|---:|---:|
| Oficial | 2,8374 | **4,1603** | 3,0772 px |
| Ajustat pe 2 REDS | **2,5940** | 4,5151 | 3,1379 px |
| Ajustat pe 100 REDS | 2,6772 | 4,6520 | **3,2048 px** |

Pierdere mai mică = mai bine pentru criteriul `L_motion + 10 × L_color`; **nu** este o măsurătoare fizică a deplasării reale. Mai multe clipuri au apropiat amplitudinea de ținta sintetică, dar **nu au îmbunătățit media pe cele șase scene REDS nevăzute în această ajustare**. Nu rezultă că 100 de clipuri sunt întotdeauna mai slabe: experimentul are o singură selecție, un singur seed și numai trei actualizări per clip în brațul mare. Nu alegem alți hiperparametri pe baza celor șase clipuri pentru a le raporta din nou ca test independent.

- [Scoruri pe fiecare clip de test](./outputs/reds100/holdout.json) · [tabelul sintetic la 1×/4×/8×](./outputs/reds100/synthetic.csv) · [ponderi pe 100](./outputs/reds100/train100/adapted.pth) · [jurnal pe 100](./outputs/reds100/train100/run.json).
- Comparații vizuale 4×: **original | 2 REDS | 100 REDS**. [Primul clip nou din lista de test, fără selecție după rezultat](./outputs/reds100/val_022_x4.mp4) · [deget](./outputs/reds100/deget_x4.mp4) · [frunze](./outputs/reds100/frunza_x4.mp4). Ultimele două exemple erau cunoscute din experimentul anterior și sunt doar pentru comparație vizuală. Credit frunze: [Joaquim Baeta](https://commons.wikimedia.org/wiki/File:Leaves_in_summer.webm), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), extras redimensionat și amplificat.

Reproducere în mediul local: descarcă o singură dată [arhiva train](https://huggingface.co/datasets/snah/REDS/resolve/main/train_sharp_bicubic.zip) și [arhiva val](https://huggingface.co/datasets/snah/REDS/resolve/main/val_sharp_bicubic.zip) în `data\raw`, cu numele originale (~3 GB în total). Pregătirea verifică amprentele SHA-256 și extrage doar cele 110 secvențe necesare.

```powershell
# Doar dacă data\frames\reds100 nu există:
.\.venv\Scripts\python.exe reds100.py prepare
# --out trebuie să fie un director nou; rularea deja verificată este în outputs\reds100.
.\.venv\Scripts\python.exe reds100.py run --out .\outputs\reds100_repetitie
```

## Refacerea mediului pe Windows

Necesar: Python 3.12 x64, `uv`, Git, placă NVIDIA și driver compatibil cu CUDA 12.8. Comenzile de mai jos sunt doar pentru o instalare nouă; modelul și mediul sunt deja prezente în proiectul configurat.

```powershell
git clone https://github.com/dangeng/flowmag.git upstream
git -C upstream switch --detach 6858ab6534e3c4e01839febf63c158edbe2c1a76
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
New-Item -ItemType Directory -Force weights | Out-Null
curl.exe --fail --location --output .\weights\raft_chkpt_00140.pth "https://drive.usercontent.google.com/download?id=1ESSaea-Roe1feFugPFycW5Dd7QCg2ZXR&export=download&confirm=t"
if ($LASTEXITCODE -ne 0) { throw "Descărcarea checkpointului a eșuat." }
if ((Get-FileHash .\weights\raft_chkpt_00140.pth).Hash -ne "997CA2DFFD788E9F4ECD5F0A8D958522E455DEDEABA1607A92A0AFBA318C455F") { throw "Checkpoint diferit de cel verificat." }
```

În VS Code selectează `.\.venv\Scripts\python.exe` ca interpretor. Folosim [dependențele locale](./requirements.txt), nu versiunile istorice ale autorilor. Nu este necesară descărcarea setului de antrenare.
