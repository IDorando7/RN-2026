# Savarina Refit — investigație 9 noiembrie 2026

Scop: îmbunătățirea predicțiilor pe test în limita de 6 minute Kaggle, păstrând
un singur MLP 784–100–10 și forward/backward în NumPy.

## Configurația livrată

`../homework3-Savarina-Refit.ipynb` execută:

1. Maximum 200 de epoci pe 48.000 de exemple, cu selecție pe validarea de 12.000.
   Zgomot 0,40, L2 0,0001, momentum 0,9, EMA 0,995 și batch 128.
2. Maximum 20 de epoci suplimentare pe toate cele 60.000 de exemple, pornind de la
   checkpoint-ul selectat. Momentum și EMA se reinițializează; rata scade de la
   0,01 la 0,001. Folosim EMA finală fără selecție pe fosta validare.
3. Predicții în `submission-Savarina-Refit.csv`.

Preprocesarea și media pixelilor din prima fază se păstrează. Este continuarea
aceluiași model, cu aceleași coordonate ale intrărilor. Recalcularea mediei fără
ajustarea biasului ar modifica funcția modelului înainte de primul update.

La viteza raportată de utilizator, prima fază durează aproximativ 280 s.
Etapa suplimentară este estimată la circa 35–40 s. Prima fază are limita internă
280 s; refit-ul are limita 340 s măsurată de la începutul notebook-ului, verificată
înainte de fiecare batch. Timpul final, inclusiv exportul, trebuie verificat pe
Kaggle. Pauzele între celule rulate manual consumă bugetul.

## Comparația configurațiilor pe două splituri

Aceeași împărțire stratificată 48.000/12.000 pentru fiecare configurație dintr-o
coloană; seed-ul modelului este 42. În ambele cazuri se compară ponderile curente
cu EMA la selecție. Nu folosim etichete de test.

| Zgomot | Validare split 1 | Validare split 2 | Media celor două |
|---|---:|---:|---:|
| 0,25 | 98,5667% | 98,6167% | 98,5917% |
| 0,40 | 98,6250% | 98,5500% | 98,5875% |

Diferența medie este neglijabilă. Nu declarăm un câștig din schimbarea zgomotului.
Păstrăm 0,40 pentru experimentul de refit și continuitatea cu notebook-ul precedent.

## Evaluarea separată a refit-ului

Simulare în trei subseturi:

- 38.400 de exemple pentru antrenarea inițială;
- 9.600 pentru selectarea checkpoint-ului;
- 12.000 pentru evaluarea înainte și după continuare, fără participare la training.

Modelul ales pe cele 9.600 pornește două ramuri independente: controlul continuă
20 de epoci pe aceleași 38.400, iar refit-ul continuă pe 48.000, adăugând cele 9.600.
În fiecare ramură momentum și EMA se resetează; datele de evaluare rămân separate.
Protocolul simulează adăugarea validării la train, folosind seturi mai mici decât
cele din livrarea finală.

| Configurație, split extern 2 | Înainte | Control, aceleași date | Refit, date suplimentare |
|---|---:|---:|---:|
| Zgomot 0,25, rata inițială 0,005 | 98,3833% | 98,3667% | 98,4250% |
| Zgomot 0,40, rata inițială 0,005 | 98,5917% | 98,5750% | 98,6000% |

Pentru zgomotul 0,40 am explorat apoi rate inițiale 0,01 și 0,02, fără creșterea
numărului de epoci. Ambele au obținut **98,6250%**; loss-ul a fost 0,046551 la
0,01 și 0,046597 la 0,02, față de 0,048580 înainte de continuare.
Am ales **0,01**. Câștigul față de modelul inițial este doar patru exemple din
12.000, deci nu este o dovadă puternică de îmbunătățire.

Această explorare a folosit scorul extern pentru alegerea ratei: splitul 2 nu mai
reprezintă un test independent al configurației selectate. Pentru o verificare
suplimentară am fixat configurația aleasă și am repetat protocolul pe splitul 3.

Configurația fixată a obținut pe splitul extern 3:

| Înainte | Control, aceleași date | Refit, date suplimentare |
|---:|---:|---:|
| 98,4083% | 98,3917% | **98,4583%** |

Loss: 0,053220 înainte, 0,053106 la control, **0,051191** după refit.
Câștigul față de modelul inițial este de șase exemple din 12.000. Acest rezultat
sprijină încercarea configurației, dar diferențele sunt mici și nu demonstrează
atingerea unui prag Kaggle.

## Rularea finală verificată

Notebook-ul livrat a executat toate cele 200+20 de epoci în **107,6 s local**,
inclusiv exportul. Scorul de validare **dinainte de refit** este **98,6250%**,
checkpoint EMA la epoca 160. Refit-ul a făcut 9.380 de actualizări pe setul de
60.000 de exemple. Accuracy pe întregul set etichetat după refit este 99,5850%,
numai ca diagnostic de antrenare.

Au fost verificate structura 784–100–10 / 79.510 parametri, valori finite float32,
cele 15.000 de predicții și ordinea ID-urilor. Am verificat și cazul în care
bugetul refit-ului este deja epuizat: nu se face nicio actualizare, iar parametrii
modelului disponibil se păstrează pentru export. Aceste verificări nu înlocuiesc
măsurarea duratei reale pe Kaggle.

## Reproducere

Scriptul `refit_study.py` citește funcțiile forward/backward/evaluate din copia
Savarina-Kaggle și folosește exclusiv `train.npz` pentru studiu.

```bash
python Lab04/experimente_mlp/refit_study.py --noise .25 --split 1 --output /tmp/split1_025.json
python Lab04/experimente_mlp/refit_study.py --noise .25 --split 2 --output /tmp/split2_025.json
python Lab04/experimente_mlp/refit_study.py --noise .4 --split 2 --output /tmp/split2_040.json
python Lab04/experimente_mlp/refit_study.py --noise .4 --nested --extra-rates --output /tmp/nested040_rates.json
python Lab04/experimente_mlp/refit_study.py --noise .4 --nested --split 3 --refit-rate .01 --output /tmp/nested040_confirm.json
```

Rulați comenzile separat pentru compararea duratelor. Investigația locală a folosit
rulări concurente; timpul studiilor nu certifică runtime-ul Kaggle.

## Interpretarea scorurilor din notebook

Scorul de validare afișat este **de dinainte de refit**. După includerea acelor
exemple în antrenare, accuracy pe setul complet este numai un diagnostic.
Nu îl raportăm drept scor de validare sau scor al competiției.

Nu am măsurat scorul Kaggle pentru noul CSV. Refit-ul este un candidat justificat
de experimente, fără promisiunea depășirii submission-ului de 98,42% sau a pragului
de 98,9%. Notebook-ul și rezultatele se păstrează private.


## Fișier primit după raportarea scorului 98,3%

`Lab04/submission (1).csv` este identic la nivel de octeți cu fișierul Kaggle
precedent `Lab04/submission.csv`: zero predicții diferite din 15.000.
Ambele au SHA-256
`370bda9941306f208df525d8e2d2e1588918b239ef4d42f5f56e0592a74e70b8`.
Structura și ID-urile sunt corecte. Față de refit-ul rulat local diferă 63 de predicții.

Nu putem interpreta scorul raportat drept o evaluare a unor predicții noi.
Trebuie verificat jurnalul Kaggle pentru numărul de actualizări din refit și
fișierul exportat (`submission-Savarina-Refit.csv`). Refolosirea fișierului anterior
sau omiterea refit-ului din cauza bugetului sunt explicații posibile, neconfirmate.
