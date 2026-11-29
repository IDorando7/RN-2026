# Investigație Savarina — 8 noiembrie 2026

Fișiere locale, de păstrat private. Notebook-ul original și CSV-ul său nu sunt modificate.

## Ce am verificat

`Lab03/Assignment2.pdf` descrie clasificatorul liniar 784–10. Cerința MLP furnizată
în conversație este diferită: 784–100–10, cu o activare neliniară între cele două
transformări afine. Savarina respectă această arhitectură și are 79.510 parametri.

Forward-ul, softmax-ul stabil numeric și backward-ul sunt corecte la inspecție.
Am extras direct funcțiile notebook-ului și am verificat prin diferențe finite
centrate 27 de parametri ai unei rețele mici, în `float64`, inclusiv L2.
Eroare absolută maximă: **1,1309 × 10⁻¹⁰**, pentru epsilon `1e-6`.

Gradientele importante sunt:

```text
dZ2 = (P - T) / batch_size
dW2 = H.T @ dZ2 + l2 * W2
dH  = (dZ2 @ W2.T) * (H > 0)
dW1 = X.T @ dH + l2 * W1
```

Împărțirea la numărul de exemple apare o singură dată. Ponderile se actualizează
după calcularea tuturor gradientelor. L2 nu penalizează biasurile.

Reexecuția celulelor originale a reprodus **98,6333%**, epoca **370**,
loss de validare **0,0488175**. Toate cele **15.000 de predicții** coincid cu
`submission-Savarina.csv`. Timpul măsurat aici a fost aproximativ **257,6 s**,
incluzând verificarea predicțiilor; este o măsurătoare locală, cu alte experimente
rulând simultan, nu runtime Kaggle.

## Particularitatea datelor

Datele au 60.000 de exemple etichetate și 15.000 de exemple fără etichete,
784 de valori uint8, între 0 și 255. Există 67 de coloane constante.
Nu am găsit duplicate exacte în train sau rânduri identice între train și test.

Exemplele și media pixelilor, rearanjate direct în 28×28, nu formează imagini
coerente. Corelația medie între coloane consecutive este aproximativ 0,017,
în timp ce media celei mai mari corelații cu altă coloană este aproximativ 0,677
(coloanele constante contribuie cu zero la acest calcul).

Aceste observații **sugerează o permutare a pixelilor**; nu am identificat sau
inversat permutarea. Nu este justificată aplicarea directă de rotații, deplasări,
deskew sau deformări elastice pe `reshape(28, 28)`.

O permutare fixă a coloanelor nu limitează expresivitatea unui strat fully connected:
se poate compensa prin aceeași reordonare a ponderilor din primul strat.
Ea invalidează însă presupunerea că pixelii vecini în matrice sunt vecini în imagine.

## De ce 98,6333% local și 98,42% pe Kaggle pot coexista

98,6333% este validarea internă: 164 de greșeli din 12.000 de exemple.
98,42% este scorul Kaggle comunicat de utilizator; nu l-am verificat independent.
Nu cunoaștem dimensiunea porțiunii de test folosite pentru scorul public.

Validarea a fost folosită pentru mai multe experimente și pentru selecția dintre
aproximativ 100 de checkpoint-uri. Scorul maxim rezultat poate fi optimist.
Aceasta este o explicație plauzibilă, nu o demonstrație a cauzei diferenței.
Pentru orientare, eroarea standard binomială la acest nivel și n=12.000 este
aproximativ 0,106 puncte procentuale; nu este un interval valid care corectează
selecția hiperparametrilor.

Savarina exportă modelul antrenat doar pe **48.000 de exemple**. Cele 12.000 de
exemple rezervate validării nu sunt ulterior folosite la antrenarea modelului final.
De asemenea, dacă Kaggle execută mai puține epoci din cauza limitei de timp,
checkpoint-ul selectat poate diferi de cel local. Comparația cere jurnalul Kaggle.

## Protocolul experimentelor

Toate variantele folosesc același split stratificat 48.000/12.000,
`random_state=1`, aceeași arhitectură și `float32`. Nicio etichetă de test nu este
disponibilă sau folosită. Media se calculează exclusiv pe train.

Scriptul `experiment.py` este un instrument de investigație, fără limită de timp
de 6 minute. Măsoară durata fiecărei configurații. Nu este un notebook Kaggle final.
Rulările de explorare au fost concurente; timpii lor nu certifică performanța
pe Kaggle. Pentru benchmarking, rulați o singură configurație la un moment dat.

Variantele cu EMA compară ponderile curente cu media exponențială a ponderilor
și selectează pe validare. Inferența folosește un singur set de ponderi 784–100–10.
Această selecție suplimentară este încă un motiv să nu tratăm scorul ca test independent.

Preprocesarea scriptului este aplicată pe întregul array înainte de indexarea
splitului. Este o operație separată pentru fiecare exemplu; nu produce leakage.
Ordinea operațiilor float32 poate diferi de notebook din cauza layout-ului memoriei.
De aceea am rerulat și **celulele originale**, separat, pentru verificarea Savarina.

## Rezultate măsurate

| Configurație | Epoci rulate | Accuracy validare | Loss validare | Epoca selectată | Secunde locale |
|---|---:|---:|---:|---:|---:|
| Savarina: celule originale | 500 | 98.6333% | 0.048817 | 370 | 257.6 |
| Aceeași configurație în script | 500 | 98.6500% | 0.048677 | 450 | 257.7 |
| Zgomot 0,40 + EMA | 200 | 98.6000% | 0.048741 | 160 | 104.9 |
| Zgomot 0,40 + EMA, rulare lungă | 450 | 98.6583% | 0.045826 | 340 | 222.4 |
| Dropout 10%, zgomot 0,20 + EMA | 200 | 98.5583% | 0.051829 | 150 | 95.2 |
| Adam, lr=0,001, zgomot 0,25 + EMA | 200 | 98.5333% | 0.049986 | 145 | 131.1 |
| Mixup α=0,10, zgomot 0,10 + EMA | 200 | 98.2500% | 0.078456 | 50 | 115.0 |
| Mixup în aceeași clasă α=0,20 + EMA | 200 | 98.1750% | 0.059247 | 120 | 129.0 |
| Zgomot multiplicativ 0,50 + EMA | 200 | 98.4917% | 0.051795 | 200 | 123.0 |

Sunt explorări cu configurații și durate diferite, nu o comparație care izolează
perfect câte o singură variabilă. În afara abaterilor explicite, batch=128,
L2=0,0001, momentum=0,9 și learning rate inițial=0,05. EMA are coeficientul 0,995.
Loss-urile sunt cross-entropy pe date curate, fără termenul L2.

Cel mai mare scor nou, **98,6583%**, înseamnă **161 de greșeli**, față de 164 în
Savarina. Diferența este **+0,025 puncte procentuale / 3 exemple**. Nu demonstrează
un progres robust și nu certifică un scor mai mare pe Kaggle.
Chiar aceeași configurație Savarina, evaluată prin scriptul cu o ordine diferită
a operațiilor float32, a ajuns la 98,6500%; nu tratăm acest efect numeric ca pe o
îmbunătățire de metodă.

Varianta cu zgomot 0,40 / 200 de epoci a selectat epoca 160 și are 168 de greșeli:
repară 41 dintre greșelile Savarina, dar introduce 45 de greșeli noi. Avantajul
observat este timpul mai mic, nu accuracy mai mare.

Dropout, Adam și mixup nu au depășit Savarina în aceste configurații testate.
Aceasta nu exclude alte configurații mai bune și nu justifică o concluzie universală
despre aceste metode. Rularea preliminară dropout cu mască float64 a fost repetată
cu mască float32; tabelul și scriptul livrat folosesc varianta float32.


## Actualizare: Kaggle se oprește la epoca 264

Utilizatorul raportează oprirea în Kaggle în jurul epocii 264. Codul Savarina
impune `training_deadline = start_time + 320.0`, verificată după fiecare epocă.
Dacă mesajul afișat este „Oprire pentru bugetul de timp”, aceasta este cauza:
oprirea este decisă de notebook, pentru a rezerva timp până la 360 s.

Scheduler-ul original folosește 500 de epoci. La epoca 264, rata este încă
0,023501, comparativ cu 0,008841 la checkpoint-ul local 370 și aproximativ
0,001 la sfârșitul ciclului. Nu se execută întreaga fază cu pași mici.

Estimarea grosieră bazată pe 264 de epoci / 320 s este de circa 242 s pentru
200 de epoci, 267 s pentru 220, 448 s pentru 370 și 606 s pentru 500.
Nu este un benchmark: încărcarea, evaluarea și variația vitezei nu scalează
perfect liniar. Remediul de testat întâi este un ciclu complet mai scurt.

**Această informație schimbă prioritatea recomandării de refit de mai jos:**
două antrenări de 200 de epoci, una pe 48.000 și una pe 60.000 de exemple,
ar necesita aproximativ 545 s la viteza raportată, deci nu încap în 6 minute.
Refit-ul rămâne o opțiune de evaluat cu un buget separat explicit, nu o etapă
care poate fi adăugată automat variantei de 200 de epoci.

## Comparații cu cicluri complete mai scurte

Această comparație folosește direct funcțiile și preprocesarea notebook-ului
original, același seed și split. La toate se schimbă și perioada cosinusului
odată cu numărul de epoci.

| Variantă | Epoci rulate | Accuracy validare | Epoca selectată |
|---|---:|---:|---:|
| Zgomot 0,25, fără EMA | 200 | 98,5667% | 195 |
| Zgomot 0,25, fără EMA | 220 | 98,5417% | 210 |
| Zgomot 0,40 + EMA 0,995 | 200 | **98,6250%** | 160 |

Copie pregătită: `../homework3-Savarina-Kaggle.ipynb`. Folosește ultima variantă,
afișează timpul în jurnal și generează `submission-Savarina-Kaggle.csv` și
`history-Savarina-Kaggle.csv`. Accuracy este locală; timpul și scorul Kaggle
rămân de verificat. Nu face refit pe validare.

Rularea integrală a copiei a fost verificată local: **98,6250%**, checkpoint EMA
la epoca **160**, **93,5 s** inclusiv export. CSV-ul are 15.000 de predicții,
clase în intervalul 0–9 și ID-urile în ordinea din sample_submission.

## Opțiune ulterioară: reantrenare pe toate datele

După alegerea configurației și duratei pe validare, antrenați un model final pe
toate cele **60.000** de exemple. Recalculați media pe acest set complet și
aplicați aceeași medie testului. Nu mai folosiți vechea validare pentru a declara
o accuracy independentă după ce exemplele ei au intrat în antrenare.

Bugetul trebuie să includă încărcarea, preprocesarea, faza de validare,
reantrenarea finală, inferența și scrierea CSV-ului. Două antrenări de câte
500 de epoci nu sunt o alegere justificată pentru limita de 360 de secunde.
O configurație care converge în aproximativ 200 de epoci merită evaluată ca
alternativă cu timp disponibil pentru refit, chiar dacă maximul validării este
ușor mai mic. Beneficiul pe test trebuie măsurat printr-o trimitere Kaggle.
Dacă refit-ul folosește epoca selectată 160 dintr-un plan de 200, păstrați perioada
cosinusului de 200; schimbarea acesteia la 160 ar schimba și evoluția ratei.
Analog, cele 370 de epoci ale Savarina au fost selectate dintr-un plan de 500.

Pentru comparații viitoare, fixați mai întâi un număr mic de configurații și
comparați-le pe încă un split sau mai multe seed-uri. Un câștig de câteva exemple
pe aceeași validare deja folosită intens nu demonstrează o îmbunătățire robustă.

## Reproducere

Din rădăcina repository-ului, câte o comandă pe rând:

```bash
python Lab04/experimente_mlp/experiment.py --name noise040 --epochs 200 --noise 0.4 --ema 0.995
python Lab04/experimente_mlp/experiment.py --name noise040_long --epochs 450 --noise 0.4 --ema 0.995
python Lab04/experimente_mlp/experiment.py --name dropout010_float32 --epochs 200 --noise 0.2 --dropout 0.1 --ema 0.995
python Lab04/experimente_mlp/experiment.py --name adam001 --epochs 200 --noise 0.25 --adam --lr 0.001 --ema 0.995
python Lab04/experimente_mlp/experiment.py --name mixup010 --epochs 200 --noise 0.1 --mixup 0.1 --ema 0.995
python Lab04/experimente_mlp/experiment.py --name sameclass020 --epochs 200 --noise 0.15 --mixup 0.2 --same-class --ema 0.995
python Lab04/experimente_mlp/experiment.py --name multiplicative --epochs 200 --noise 0.5 --noise-mode multiplicative --ema 0.995
```

Sunt necesare NumPy, scikit-learn pentru split și threadpoolctl pentru limitarea
firelor BLAS. Scriptul salvează metrici și istoric în JSON, iar la rerulare salvează
și checkpoint-ul NPZ. `--split` și `--seed` permit verificări suplimentare.
Fișierele JSON păstrate în `results/` documentează rulările efectuate.

## Ce spune literatura și unde se aplică

- [Dropout — Srivastava et al., JMLR 2014](https://www.jmlr.org/papers/v15/srivastava14a.html)
  elimină aleator unități în timpul antrenării. Este compatibil cu cerința, dar
  avantajele descrise în lucrare nu garantează un câștig pentru numai 100 de neuroni.
- [Mixup — Zhang et al., ICLR 2018](https://arxiv.org/abs/1710.09412)
  interpolează atât intrările, cât și etichetele. Funcționează indiferent de
  ordinea fixă a pixelilor; rezultatul trebuie verificat pe acest dataset.
- [SWA — Izmailov et al., UAI 2018](https://arxiv.org/abs/1803.05407)
  studiază media ponderilor din aceeași traiectorie de antrenare. EMA testată aici
  este o altă regulă de mediere; nu reprezintă o reproducere a algoritmului SWA.
- [Simard et al., 2003](https://www.microsoft.com/en-us/research/publication/best-practices-for-convolutional-neural-networks-applied-to-visual-document-analysis/)
  susțin extinderea setului de antrenare prin deformări ale imaginilor.
  Aplicarea la datele de față ar necesita mai întâi stabilirea ordinii spațiale.
- [Documentația OpenCV: deskew](https://docs.opencv.org/4.x/dd/d3b/tutorial_py_svm_opencv.html)
  descrie corectarea înclinării pe baza momentelor imaginii. Presupune coordonate
  spațiale reale, pe care `reshape` singur nu le furnizează aici.
- [Documentația scikit-learn: capcane de evaluare](https://scikit-learn.org/stable/common_pitfalls.html)
  explică separarea datelor și învățarea transformărilor numai pe train.

Pagina competiției nu a putut fi citită prin instrumentul web. Cerințele folosite
sunt cele furnizate în conversație; nu am presupus reguli suplimentare privind
ensemble-uri sau surse externe de date. Nu am publicat notebook-uri și nu am
trimis predicții la Kaggle.
