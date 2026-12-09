# TECH-DEMO 1 · Plan pentru prezentarea din 10 decembrie 2026

**Ce vrem să arătăm:** (1) cum arată o mișcare amplificată; (2) cât de aproape ajunge modelul de factorul cerut pe un exemplu măsurabil; (3) cum învață generatorul fără un video-țintă cu mișcarea deja amplificată.

**Ordinea de lucru:** demonstrația vizuală, verificarea gradientului și testul de 1 pixel sunt gata. **Pentru prezentare urmează slide-urile și repetiția.**

## 1. Punctul de plecare — verificat

- [x] Mediul local funcționează: Python 3.12, PyTorch cu CUDA, calcul verificat pe RTX 5080 Laptop. [Instrucțiuni de rulare](./README.md).
- [x] [Demo-ul `twocats` la 4×](./outputs/twocats_x4.mp4) a fost generat cu checkpointul autorilor și verificat prin decodare: 20 de cadre la 30 fps. Stânga = original, dreapta = predicție. Primul cadru este referința comună.
- [x] [Pasul de antrenare](./train_step.py) a rulat pe o pereche reală, fără etichete. În [raport](./outputs/train_step.json), norma gradientului din pierderea de mișcare este **0,421**, modificarea maximă în primul tensor de ponderi este **≈ 0,00001**, iar `raft_unchanged` este `true`.

**Ce putem afirma deja:** gradientul trece prin RAFT și actualizează U-Net-ul. **Ce nu putem afirma:** că un singur pas a îmbunătățit calitatea sau că fiecare mișcare din `twocats` este exact de patru ori mai mare. Clipul folosește modelul publicat, nu modelul după acel pas.

## 2. Testul de 1 pixel — verificat

- [x] **Intrare:** 32 de cadre PNG, un ciclu între −1 și +1 px pe un fundal fix; [traiectoria pe cadre](./outputs/test_1px/trajectories.csv) pornește de la zero.
- [x] **Calibrare independentă de RAFT:** corelația recuperează 1,000 px amplitudine pe intrare și 0,000 px pe fundal.
- [x] **Inferență și măsurare:** am păstrat predicțiile PNG și am calculat amplitudinea și mișcarea fundalului la 1×, 4× și 8×.
- [x] **Dovezi pentru slide:** [graficul țintă/predicție la 4×](./outputs/test_1px/trajectory_x4.png) și [tabelul celor trei rulări](./outputs/test_1px/summary.csv).

**De spus pe slide:** „Am cerut 4 px amplitudine și am măsurat 3,077 px. Pe această secvență, FlowMag amplifică mișcarea, dar rămâne cu 0,923 px sub țintă.”

## 3. De făcut azi — pregătim prezentarea (30–45 min)

Scenariu propus pentru **5 minute**:

| Timp | Ce arătăm | Ideea de transmis |
|---|---|---|
| 0:00–0:35 | Problema și primul cadru din `twocats` | Amplificăm **deplasarea față de primul cadru**, nu dimensiunea imaginii sau viteza de redare. |
| 0:35–1:30 | O schemă: `(primul cadru, cadrul curent, α) → U-Net → cadru prezis` | La antrenare, RAFT compară fluxul prezis cu `α × fluxul original`. A doua pierdere compară culorile după aliniere. La inferență ajunge U-Net-ul. |
| 1:30–2:15 | Originalul și predicția la 4×, în buclă | Indicăm o singură zonă unde se vede diferența; lăsăm publicul să urmărească ambele jumătăți. |
| 2:15–3:20 | Graficul și tabelul de la pasul 2 | Separăm clar **factorul cerut** de **factorul măsurat**. Dacă testul nu e validat, spunem asta. |
| 3:20–4:20 | Cele trei valori relevante din raportul pasului de antrenare | Gradient nenul din pierderea de mișcare; generator actualizat; RAFT neschimbat. Nu am reantrenat întregul model. |
| 4:20–5:00 | Contribuția noastră, o limitare și sursele | Autorii furnizează arhitectura și ponderile. Noi demonstrăm rularea locală, comparația video și verificarea gradientului; raportăm separat ce am măsurat. |

- [ ] Punem pe ultimul slide [articolul](https://arxiv.org/abs/2311.17056) și [codul oficial FlowMag](https://github.com/dangeng/flowmag).
- [ ] Pregătim răspunsul la „De ce *self-supervised*?”: pentru generator, ținta de mișcare vine din cele două cadre, nu dintr-un video amplificat etichetat. RAFT folosit aici a fost preantrenat supervizat.

## 4. Repetiție azi și verificare mâine (15–20 min)

- [ ] Refacem o dată demonstrația în PowerShell, din rădăcina proiectului. Scriem videoclipul de repetiție separat, ca să păstrăm exemplarul verificat:

  ```powershell
  .\.venv\Scripts\python.exe demo.py --alpha 4 --output .\outputs\repetitie_x4.mp4
  .\.venv\Scripts\python.exe train_step.py
  Get-Content .\outputs\train_step.json
  ```

- [ ] Vizionăm clipul în buclă și alegem zona pe care o indicăm. Repetăm cu cronometru; dacă depășim 5 minute, scurtăm explicația arhitecturii, nu demonstrația.
- [ ] Punem într-un singur loc slide-urile, MP4-ul verificat, raportul și graficul (dacă este validat). Exportăm slide-urile și în PDF; verificăm că se deschid fără internet.
- [ ] **Mâine, înainte de prezentare:** conectăm laptopul la alimentare, testăm proiectorul și deschidem deja clipul și raportul. Dacă rularea live nu pornește, redăm MP4-ul existent și arătăm raportul salvat. Nu reinstalăm nimic în timpul prezentării.

## 5. Numai dacă pașii 2–4 sunt gata

- [x] Am pregătit [clipul de test cu frunzele](./data/raw/test_final/frunza.mp4). Credit pentru slide: [*Leaves in summer* — Joaquim Baeta](https://commons.wikimedia.org/wiki/File:Leaves_in_summer.webm), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); extras de 6 secunde, redimensionat și fără sunet.
  În original pare să se miște și cadrul. Fără un reper fix nu putem separa tremurul frunzei de mișcarea camerei. Folosim clipul ca exemplu de limită, nu ca dovadă de amplificare exactă; pentru asta arătăm testul de 1 pixel.
- [x] Am ajustat modelul în 48 de pași pe `guitar` și `camera` și am salvat ponderile separat. Pe `subway` (validare, nu test final), pierderea a trecut de la 0,302256 la 0,293798. [Clip ajustat la 4×](./outputs/mit_finetune/subway_adapted_x4.mp4) · [jurnalul experimentului](./outputs/mit_finetune/run.json).
- [x] Comparația finală este gata: [deget 4×](./outputs/test_final/deget_x4.mp4) · [frunze 4×](./outputs/test_final/frunza_x4.mp4). Panouri: **original | oficial | ajustat**. Pentru a ilustra limitele, pune pauză în jur de **7,4 s** la deget: în ambele predicții se văd dâre. Pe [testul sintetic](./outputs/test_final/comparatie_1px.csv), la 4× modelul ajustat mișcă mai puțin fundalul, dar nu apropie amplitudinea de țintă.
- [x] **Extensie: ajută 100 de filmări?** Am comparat 2 vs. 100 de secvențe REDS, câte 300 de actualizări pentru fiecare. La ținta sintetică de 4 px: **3,138 px → 3,205 px**. Pe cele 6 clipuri de test, pierderea medie este **4,515 → 4,652** (mai mic = mai bine); oficialul are **4,160**. Concluzie: precizie mai bună pe exemplul controlat, nu și pe media scenelor reale. Pentru slide: [comparație 4×, original / 2 / 100](./outputs/reds100/val_022_x4.mp4) · [datele și protocolul](./README.md#experiment-extins-2-vs-100-de-filmări-reale).

**Nu intră în termenul de mâine:** antrenare de la zero, reproducerea întregului set de date, interfață grafică sau segmentare cu mască.
