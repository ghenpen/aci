# FlowMag — pașii de la demo la proiectul final

**Obiectiv:** pornind de la o filmare cu mișcare subtilă și un factor ales, să putem genera un video comparativ, să măsurăm cât s-a amplificat mișcarea și să verificăm dacă ajustarea modelului pe clipuri neetichetate îl ajută pe clipuri noi.

Acesta este planul de implementare și predare. [Planul prezentării](./PLAN_PREZENTARE.md) acoperă separat demonstrația de mâine. Bifăm o etapă doar când există rezultatul descris la **Gata când**.

## 1. Stabilim referința — finalizat

- [x] Am configurat [mediul local și instrucțiunile de rulare](./README.md).
- [x] Am rulat [inferența](./demo.py) cu ponderile oficiale. [Rezultat: `twocats` la 4×](./outputs/twocats_x4.mp4), original și predicție alăturate, 20 de cadre la 30 fps.
- [x] Am verificat [un pas de antrenare](./train_step.py): gradientul din pierderea de mișcare ajunge la generator, generatorul se modifică, iar RAFT rămâne neschimbat. [Dovada numerică](./outputs/train_step.json).

**Ce păstrăm ca referință:** checkpointul oficial, clipul și raportul de mai sus. Pasul de antrenare nu a salvat un model nou și nu dovedește o îmbunătățire a calității.

## 2. Construim testul de 1 pixel — finalizat

- [x] Am generat 32 de cadre reproductibile și am salvat [traiectoria cunoscută și măsurătorile pe cadre](./outputs/test_1px/trajectories.csv).
- [x] Am calibrat corelația fără RAFT: amplitudine de intrare 1,000 px (interval admis 0,9–1,1 px) și deplasare maximă a fundalului 0,000 px (prag 0,1 px).
- [x] Am păstrat predicțiile PNG la 1×, 4× și 8×. [Tabelul](./outputs/test_1px/summary.csv) raportează amplitudinea `(max − min) / 2`, eroarea față de țintă și deplasarea nedorită a fundalului.

**Rezultat verificat:** la 4× am măsurat **3,077 px**, nu 4 px. [Comanda documentată](./README.md#testul-sintetic-de-1-pixel) regenerează tabelul și [graficul](./outputs/test_1px/trajectory_x4.png).

## 3. Pregătim filmările reale — finalizat

- [x] Am documentat [sursele și rolurile](./README.md#datele-folosite-înainte-de-testul-final): `guitar` și `camera` pentru ajustare, `subway` pentru validare. Nicio filmare nu este împărțită între seturi.
- [x] Am verificat traseul MP4 → PNG-uri numerotate → [comparație la 4×](./outputs/guitar_official_x4.mp4), la FPS-ul sursei. [Comenzile pentru un clip propriu](./README.md#filmare-reală-de-la-mp4-la-comparație) folosesc același traseu.
- [x] Primul clip de test este [frunza](./data/raw/test_final/frunza.mp4): primele 6 secunde din [*Leaves in summer* de Joaquim Baeta](https://commons.wikimedia.org/wiki/File:Leaves_in_summer.webm), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Am redimensionat la 640×360 și am eliminat sunetul; nu am amplificat mișcarea. Este o sursă publică, nu o filmare proprie.
- [x] Am adăugat filmarea proprie cu degetul și i-am normalizat timpii la 30 fps pentru ambele modele. Niciun clip de test nu a fost folosit la ajustare sau selecție.
- [x] Am rulat ambii generatori la 1×, 4× și 8×, cu aceeași referință, rezoluție, ordine și rată de redare pentru fiecare clip.

**Gata când:** o altă persoană poate porni de la un clip propriu și obține comparația original/predicție doar urmând instrucțiunile. Există o listă a clipurilor, a rolului fiecăruia și a rezultatelor de referință.

## 4. Trecem de la un singur pas la ajustarea modelului — finalizat

- [x] Am rulat [48 de pași de ajustare](./finetune.py) pe perechi neetichetate, pornind de la ponderile oficiale.
- [x] Am verificat că RAFT este neschimbat și am salvat separat pierderea de mișcare și cea de culoare pentru fiecare pas în [jurnal](./outputs/mit_finetune/run.json).
- [x] Am selectat pe validare [checkpointul ajustat de la pasul 48](./outputs/mit_finetune/adapted.pth) și l-am salvat separat. Scor de validare: 0,302256 oficial → 0,293798 ajustat.
- [x] Am reîncărcat checkpointul într-un proces nou și am generat [clipul de validare la 4×](./outputs/mit_finetune/subway_adapted_x4.mp4).

**Gata când:** avem un checkpoint ajustat care poate fi reîncărcat și un jurnal din care putem reface experimentul. Scăderea pierderii de antrenare nu ține locul evaluării.

## 5. Comparăm modelul oficial cu cel ajustat — finalizat

- [x] [Tabel comun](./outputs/test_final/comparatie_1px.csv), pe aceleași cadre sintetice la 1×, 4× și 8×. Ajustarea reduce mișcarea fundalului, dar la 4× și 8× modelul oficial este puțin mai aproape de ținta de amplitudine.
- [x] Am verificat cele șase MP4-uri sincronizate. La 4×: [deget](./outputs/test_final/deget_x4.mp4) · [frunze](./outputs/test_final/frunza_x4.mp4).
- [x] Am separat [observațiile vizuale de măsurarea sintetică](./README.md#testul-final-oficial-vs-ajustat): fără etalon pe clipurile reale, nu pretindem că am măsurat acolo exact factorul cerut.

**Gata când:** raportul arată unde ajustarea ajută, unde nu ajută și ce nu putem concluziona din datele noastre. Un rezultat negativ documentat este un rezultat valid.

## 6. Verificăm și predăm proiectul

- [ ] Testăm cazurile care pot invalida demonstrația: factorul 1×, două cadre identice, păstrarea numărului de cadre și a FPS-ului. Confirmăm că un director fără suficiente cadre produce o eroare clară.
- [ ] Completăm [README-ul](./README.md) cu comenzile efectiv verificate, în ordine: instalare → inferență pe clip propriu → test sintetic → ajustare → evaluare. Indicăm fișierele rezultate după fiecare comandă.
- [ ] Pregătim pachetul de predare: codul, instrucțiunile de obținere a ponderilor și datelor, configurația experimentului, checkpointul ajustat sau o modalitate de a-l obține, videoclipurile comparative, tabelul, graficul și raportul scurt. Cităm [articolul](https://arxiv.org/abs/2311.17056) și [implementarea autorilor](https://github.com/dangeng/flowmag); distingem contribuțiile noastre de cele preluate.
- [ ] Refacem traseul documentat dintr-un mediu curat, fără a suprascrie rezultatele de referință.

**Definiția de „finalizat”:** altcineva poate genera un video amplificat, reproduce măsurarea de 1 px și compara ponderile oficiale cu cele ajustate fără explicații orale din partea noastră.

**În afara versiunii finale de bază:** antrenarea de la zero pe întregul set din articol, aplicația grafică și amplificarea selectivă cu mască. Le abordăm doar după ce etapele de mai sus sunt bifate.
