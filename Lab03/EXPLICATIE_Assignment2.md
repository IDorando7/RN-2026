# Explicația pas cu pas a soluției Assignment 2

Acest document explică implementarea din [Assignment2.ipynb](Assignment2.ipynb), în ordinea în care se execută celulele. Modelul învață să atribuie fiecărui exemplu una dintre cele 10 clase, folosind un vector cu 784 de caracteristici.

În execuția salvată, modelul selectat a obținut **92,5154% accuracy pe validare**, adică **5.550 de predicții corecte din 5.999**. Pentru a înțelege acest rezultat, trebuie urmărite separat antrenarea, selecția modelului și generarea predicțiilor pentru Kaggle.

## 1. Ce fel de model construim?

Avem un singur strat cu 10 ieșiri. Fiecare ieșire calculează un scor pentru o clasă, pornind de la aceleași 784 de intrări. Nu există straturi ascunse.

Parametrii care se învață sunt:

| Parametru | Dimensiune | Semnificație |
|---|---|---|
| `W` | `(784, 10)` | Importanța fiecărei caracteristici pentru fiecare clasă |
| `b` | `(10,)` | Un termen liber, numit bias, pentru fiecare clasă |

Sunt în total `784 × 10 + 10 = 7.850` de parametri antrenabili.

Pentru clasa `k`, scorul unui exemplu `x` este:

$$
z_k = \sum_{j=1}^{784} x_j W_{jk} + b_k.
$$

O pondere pozitivă contribuie la creșterea scorului când caracteristica respectivă este prezentă; una negativă contribuie la scăderea lui. Biasul permite deplasarea scorului independent de intrări.

În această temă, cele 10 ieșiri sunt tratate împreună prin **softmax**. Implementarea este un clasificator multiclasă cu softmax, nu un perceptron binar cu funcție prag.

## 2. Pregătirea mediului

Prima celulă de cod importă NumPy și câteva module standard Python:

- `numpy`: matrici, operații numerice și generatorul aleator;
- `pathlib`: construirea căilor către fișiere;
- `csv`: citirea și scrierea fișierului de predicții;
- `perf_counter`: măsurarea duratei antrenării;
- `os`: configurarea numărului de fire folosite de biblioteca numerică.

Calculele modelului sunt implementate explicit. Nu folosim un clasificator gata construit din scikit-learn, PyTorch sau TensorFlow.

Limitarea BLAS la un fir poate reduce costul administrării mai multor fire pentru aceste operații cu doar 10 coloane la ieșire. `threadpoolctl` este opțional și permite aplicarea limitei chiar dacă NumPy fusese importat deja.

Două valori controlează operațiile aleatoare:

```python
SPLIT_SEED = 42
TRAIN_SEED = 7
```

Prima controlează împărțirea datelor; a doua controlează ordinea exemplelor în timpul antrenării. Folosirea acelorași seed-uri face aceste alegeri reproductibile. Pot exista mici diferențe numerice între medii de execuție diferite.

## 3. Încărcarea datelor

Notebookul citește două arhive NumPy:

| Variabilă | Sursă | Dimensiune | Conținut |
|---|---|---|---|
| `X_train` | `train.npz`, cheia `data` | `(60000, 784)` | Exemplele etichetate, înainte de separare |
| `y_train` | `train.npz`, cheia `labels` | `(60000,)` | Clasele corecte ale acestor exemple |
| `X_test` | `test.npz`, cheia `data` | `(15000, 784)` | Exemplele pentru predicțiile Kaggle |

Fiecare linie din `X_train` descrie un exemplu. Fiecare coloană este o caracteristică, iar `y_train[i]` reprezintă clasa corectă pentru linia `X_train[i]`.

Valorile de intrare sunt între `0` și `255`. Etichetele sunt numere întregi de la `0` la `9` și sunt păstrate exact cum apar în arhivă.

Instrucțiunile `assert` verifică dimensiunile, existența celor 10 clase, intervalul valorilor și absența valorilor `NaN` sau infinite. O eroare de format este astfel detectată înainte de antrenare.

`allow_pickle=False` permite încărcarea datelor numerice fără a activa deserializarea obiectelor Python. Blocurile `with` închid arhivele după citire.

## 4. Separarea datelor de antrenare și validare

Nu este suficient să măsurăm cât de bine clasifică modelul exemplele din care a învățat. Rezervăm o parte dintre exemple pentru validare.

Funcția `stratified_split` execută următorii pași pentru fiecare clasă:

1. Găsește indicii exemplelor care aparțin clasei.
2. Amestecă aleator acești indici.
3. Rezervă aproximativ 10% pentru validare.
4. Păstrează restul pentru antrenare.

La final, amestecă separat indicii celor două grupuri. Împărțirea este **stratificată**: fiecare clasă este reprezentată în proporții apropiate în ambele grupuri.

Rezultatul concret este:

- **54.001 exemple** în `X_fit`, `y_fit`, folosite pentru actualizarea parametrilor;
- **5.999 exemple** în `X_validation`, `y_validation`, folosite pentru evaluare și selecție.

Validarea are 5.999 de exemple deoarece numărul rezervat se rotunjește separat pentru fiecare clasă. Verificările confirmă că nu există suprapunere și că fiecare exemplu inițial apare în exact unul dintre grupuri.

**Distincție importantă:** exemplele de validare nu intră în calculul gradientului, dar scorurile lor sunt folosite la alegerea hiperparametrilor și a epocii. Prin urmare, scorul raportat este un scor de selecție pe validare, nu unul măsurat pe un al doilea set independent, rămas complet nefolosit în dezvoltarea soluției.

## 5. Preprocesarea fiecărui exemplu

Funcția `preprocess` aplică trei transformări, identice pentru antrenare, validare și test.

### 5.1. Conversia la `float32` și împărțirea la 255

```python
features = raw.astype(np.float32) / np.float32(255.0)
```

Datele întregi devin numere reale în intervalul `[0, 1]`. De exemplu, `255` devine `1`, iar `0` rămâne `0`. Tipul `float32` reduce memoria necesară față de `float64`.

### 5.2. Transformarea de putere

```python
features = features ** 0.5
```

Puterea `0.5` înseamnă rădăcină pătrată. De exemplu, `0.25` devine `0.5`, în timp ce `0` și `1` rămân neschimbate. Astfel, intensitățile intermediare capătă o importanță relativă mai mare față de cele maxime.

### 5.3. Normalizarea normei vectorului

Calculăm norma euclidiană a fiecărui vector:

$$
\lVert x\rVert_2 = \sqrt{\sum_{j=1}^{784} x_j^2}.
$$

Apoi îl rescalăm:

$$
x_{\text{nou}} = x\cdot\frac{7}{\max(\lVert x\rVert_2,10^{-8})}.
$$

Un exemplu nenul obișnuit ajunge astfel la norma 7. Aceasta reduce diferențele de scară dintre exemple. Un vector complet nul rămâne nul, iar valoarea `1e-8` împiedică împărțirea la zero.

După această etapă, valorile individuale **nu mai sunt garantat în `[0, 1]`**. Numărul caracteristicilor rămâne însă 784. `np.ascontiguousarray` pregătește o reprezentare contiguă în memorie, potrivită pentru înmulțirile matriciale.

Transformarea se calculează separat pentru fiecare exemplu, fără a estima medii sau deviații din validare/test. Ea este neliniară în datele brute; stratul antrenabil rămâne liniar în caracteristicile deja transformate.

## 6. Forward propagation: de la intrări la probabilități

Funcția `forward` calculează predicțiile curente fără să modifice parametrii.

### 6.1. Calculul scorurilor

```python
logits = X @ W + b
```

Pentru un batch cu `m` exemple:

| Operație sau variabilă | Dimensiune |
|---|---|
| `X` | `(m, 784)` |
| `W` | `(784, 10)` |
| `X @ W` | `(m, 10)` |
| `b` | `(10,)`, adăugat fiecărei linii prin broadcasting |
| `logits` | `(m, 10)` |

Fiecare linie conține cele 10 scoruri ale unui exemplu. Scorurile, numite și *logits*, pot fi pozitive sau negative și nu sunt încă probabilități.

### 6.2. Softmax stabil numeric

Pentru fiecare linie scădem scorul maxim:

```python
shifted = logits - logits.max(axis=1, keepdims=True)
```

Scăderea aceleiași constante din toate scorurile unei linii nu schimbă rezultatul softmax. În schimb, împiedică apariția unor exponențiale foarte mari.

Calculăm apoi:

$$
P_{ik}=\frac{e^{Z_{ik}-\max_j Z_{ij}}}
{\sum_j e^{Z_{ij}-\max_j Z_{ij}}}.
$$

Probabilitățile unei linii au suma 1. Predicția este clasa cu probabilitatea maximă:

```python
predicted = probabilities.argmax(axis=1)
```

### 6.3. Logaritmul probabilităților

Funcția returnează și:

```python
log_probabilities = shifted - np.log(normalizer)
```

Aceasta calculează direct logaritmul probabilităților printr-o formulă stabilă. Dacă o probabilitate foarte mică se rotunjește numeric la zero, calcularea ulterioară a lui `log(0)` ar produce o problemă; formula directă evită această situație pentru scorurile finite folosite aici.

## 7. Calculul erorii: cross-entropy și regularizare L2

Pentru un exemplu cu eticheta corectă `y_i`, cross-entropy este:

$$
L_i=-\log P_{i,y_i}.
$$

Se ia probabilitatea clasei **corecte**, chiar dacă modelul a prezis altă clasă. Dacă probabilitatea corectă este `0.9`, eroarea este aproximativ `0.105`; dacă este `0.1`, eroarea este aproximativ `2.303`. O predicție greșită și foarte sigură este astfel penalizată puternic.

Funcția `loss_and_gradients` implementează forma generală:

$$
L=-\frac{1}{m}\sum_{i=1}^{m}s_i\log P_{i,y_i}
+\frac{\lambda}{2}\sum_{j,k}W_{jk}^2.
$$

Aici, `s_i` este ponderea exemplului, iar `lambda` controlează regularizarea. Când toate ponderile sunt 1, primul termen este cross-entropy standard.

Regularizarea L2 penalizează ponderile `W` foarte mari și poate reduce supraînvățarea. În configurația finală, `lambda = 3e-5`. Biasul `b` nu este regularizat.

## 8. Backward propagation: cum știm ce trebuie modificat?

Gradientul indică modul în care variază eroarea când modificăm fiecare parametru. Pentru combinația softmax și cross-entropy, derivata față de scoruri are o formă simplă.

Fără ponderare și fără media pe batch, aceasta este `P - Y`, unde `Y` este reprezentarea one-hot a etichetei corecte.

Exemplu simplificat, cu numai trei clase și clasa corectă `2`:

```text
P     = [0.1, 0.7,  0.2]
Y     = [0.0, 0.0,  1.0]
P - Y = [0.1, 0.7, -0.8]
```

Semnul negativ pentru clasa corectă arată că mărirea scorului ei poate reduce eroarea. Pentru celelalte clase, gradientul are semn pozitiv.

Codul evită construirea explicită a matricei one-hot:

```python
delta = probabilities.copy()
delta[rows, y] -= 1.0
```

Scade 1 numai din coloana clasei corecte a fiecărui exemplu. Apoi aplică ponderarea și media pe batch:

$$
D_{ik}=\frac{s_i}{m}(P_{ik}-Y_{ik}).
$$

Gradienții parametrilor sunt:

$$
\nabla_W L=X^T D+\lambda W,
\qquad
\nabla_b L=\sum_i D_i.
$$

`X.T @ delta` are dimensiunea `(784, 10)`, exact ca `W`. Suma pe linii are dimensiunea `(10,)`, exact ca `b`. Termenul `lambda * W` este derivata penalizării L2.

Cu gradient descent simplu am face `W -= learning_rate * grad_W` și analog pentru `b`. În notebook, actualizarea include și momentum, explicat mai jos.

## 9. Verificarea numerică a gradientului

Înainte de antrenarea pe datele reale, notebookul verifică formulele pe un exemplu sintetic mic.

Pentru un parametru `theta`, derivata numerică este aproximată prin:

$$
\frac{\partial L}{\partial\theta}
\approx\frac{L(\theta+\varepsilon)-L(\theta-\varepsilon)}{2\varepsilon},
\qquad\varepsilon=10^{-6}.
$$

Codul modifică temporar un parametru, calculează cele două valori ale erorii, apoi restaurează parametrul. Compară rezultatul cu derivata calculată de `loss_and_gradients`.

Verificarea folosește `float64` pentru precizie și examinează 25 de poziții din `W` și toate cele 10 valori din `b`, atât fără ponderi ale exemplelor, cât și cu ponderi. Ambele cazuri includ regularizare L2.

Eroarea absolută maximă observată este **4,88 × 10⁻¹⁰**, sub pragul impus de `1e-7`. Sunt verificate și suma probabilităților și comportamentul softmax pentru scoruri foarte mari.

Aceste verificări susțin corectitudinea calculului gradientului și a stabilității numerice. Ele nu garantează, prin ele însele, o anumită accuracy.

## 10. Parametrii de antrenare

Configurația folosită în notebook este:

| Parametru | Valoare | Rol |
|---|---|---|
| `epochs` | `240` | Numărul de treceri prin setul de antrenare în etapa de selecție |
| `schedule_epochs` | `240` | Durata de referință a programului ratei de învățare |
| `batch_size` | `256` | Numărul maxim de exemple pentru o actualizare |
| `learning_rate` | `0.15` | Rata inițială de învățare |
| `momentum` | `0.9` | Persistența direcțiilor anterioare ale gradientului |
| `l2` | `0.00003` | Intensitatea regularizării ponderilor modelului |
| `weight_power` | `0.5` | Exponentul folosit la ponderarea exemplelor |
| `weight_epochs` | `(10, 20, 30)` | Indicii epocilor la începutul cărora se recalculează ponderile exemplelor |

O **epocă** înseamnă o trecere prin toate exemplele de antrenare. Un **mini-batch** este un grup mai mic de exemple pe care calculăm un gradient și actualizăm parametrii.

## 11. Inițializarea modelului

`fit_perceptron` pornește cu `W` și `b` egale cu zero. Vitezele folosite de momentum sunt tot zero, iar ponderile exemplelor sunt inițial 1.

Înaintea primei actualizări, toate scorurile sunt zero, deci fiecare clasă primește probabilitatea `0.1`.

Inițializarea cu zero este utilizabilă pentru acest clasificator fără strat ascuns: gradientul fiecărei coloane depinde de etichetele clasei respective. Nu trebuie confundată cu inițializarea tuturor neuronilor unui strat ascuns identic, unde simetria poate împiedica învățarea unor reprezentări diferite.

## 12. Ponderarea exemplelor în timpul antrenării

Primele **10 epoci** folosesc ponderi egale. La indicii de epocă `10`, `20` și `30`, înaintea actualizărilor acelei epoci, modelul calculează probabilitățile pentru toate exemplele de antrenare.

Deoarece numărătoarea internă începe de la zero, acestea sunt începuturile epocilor afișate **11, 21 și 31**.

Pentru fiecare exemplu, extragem probabilitatea atribuită etichetei corecte și calculăm:

$$
s_i=0.05+0.95\sqrt{P(y_i\mid x_i)}.
$$

Înainte de normalizarea ponderilor:

- probabilitatea corectă `0.81` produce ponderea `0.905`;
- probabilitatea corectă `0.04` produce ponderea `0.24`.

Apoi împărțim toate ponderile la media lor, astfel încât media finală să fie 1. Aceasta păstrează o scară comparabilă a contribuției globale a exemplelor la gradient. Ponderile finale pot depăși 1.

Exemplele pe care modelul le explică greu au o contribuție mai mică la antrenare, dar nu sunt eliminate. Această alegere poate ajuta un model cu o capacitate limitată, însă nu reprezintă o regulă care îmbunătățește orice problemă și poate reduce atenția acordată unor exemple dificile legitime.

Ponderile sunt calculate exclusiv pe datele de antrenare și sunt tratate ca valori fixe între recalculări. **Nu derivăm prin formula care le produce.** Gradienții folosiți sunt cei ai cross-entropy ponderate, cu ponderile curente ținute fixe.

Aceasta este o extensie a antrenării standard din enunț. Nu se adaugă straturi ascunse sau parametri antrenabili suplimentari. Nu trebuie confundate ponderile exemplelor `s_i` cu ponderile modelului `W`.

## 13. Scăderea ratei de învățare

La fiecare epocă, rata de învățare este calculată astfel:

$$
\eta_t=0.15\left[0.05+0.95\cdot\frac{1+\cos(\pi t/240)}{2}\right],
$$

unde `t` este indicele epocii, începând de la zero.

Rata pornește de la `0.15` și scade treptat spre `0.0075`. Pașii mai mari de la început permit modificări mai rapide ale parametrilor; pașii mai mici de la final reduc amplitudinea actualizărilor.

Programul este stabilit în avans și nu depinde de scorul de validare al epocii curente.

## 14. Ce se întâmplă într-un mini-batch?

La începutul fiecărei epoci, indicii exemplelor sunt amestecați. Modelul parcurge apoi grupuri de cel mult 256 de indici. Ultimul grup poate fi mai mic, iar funcția gradientului folosește dimensiunea reală a acestuia.

Pentru fiecare grup:

1. Selectăm intrările, etichetele și ponderile exemplelor.
2. Calculăm scorurile și probabilitățile prin `forward`.
3. Calculăm loss și gradienții prin `loss_and_gradients`.
4. Actualizăm vitezele de momentum.
5. Actualizăm `W` și `b`.

Formula de momentum implementată este:

$$
v_W\leftarrow0.9v_W+\nabla_W L,
\qquad W\leftarrow W-\eta_t v_W,
$$

$$
v_b\leftarrow0.9v_b+\nabla_b L,
\qquad b\leftarrow b-\eta_t v_b.
$$

Viteza acumulează informație din actualizările precedente. Direcțiile repetate ale gradientului se pot întări, iar oscilațiile se pot reduce. În această implementare, gradientul nou nu este înmulțit cu `1 - momentum`.

Loss este calculată în funcție, dar bucla folosește direct gradienții returnați. Nu există un mecanism automat de diferențiere: toate aceste operații sunt scrise explicit în NumPy.

## 15. Evaluarea și păstrarea celui mai bun model

După fiecare epocă se evaluează întregul set de validare. Funcția `evaluate` calculează două valori diferite:

$$
\text{accuracy}=\frac{\text{numărul predicțiilor corecte}}{\text{numărul exemplelor}}.
$$

Accuracy verifică doar dacă a fost aleasă clasa corectă. Cross-entropy măsoară și câtă probabilitate primește clasa corectă. Cele două valori nu trebuie să evolueze perfect împreună.

**La validare nu ponderăm exemplele și nu adăugăm penalizarea L2 la cross-entropy raportată.** Fiecare exemplu contează egal în accuracy.

Modelul este selectat folosind comparația:

```python
(accuracy, -loss) > best_score
```

Aceasta preferă accuracy mai mare; la egalitate, preferă cross-entropy mai mică. `W.copy()` și `b.copy()` păstrează parametrii epocii selectate, fără ca actualizările ulterioare să îi modifice.

Antrenarea continuă până la 240 de epoci. **Nu este early stopping**: se termină toate epocile configurate și apoi se returnează cel mai bun checkpoint, nu neapărat parametrii ultimei epoci.

În execuția salvată:

| Măsură | Rezultat |
|---|---|
| Epoca selectată | **48** |
| Accuracy pe cele 54.001 exemple de antrenare | **93,7723%** |
| Accuracy pe cele 5.999 exemple de validare | **92,5154%** |
| Cross-entropy pe validare | **0,32625** |

Instrucțiunea `assert validation_accuracy >= 0.925` verifică pragul cerut. Ea nu îmbunătățește modelul; doar întrerupe execuția dacă rezultatul măsurat este insuficient.

## 16. Matricea de confuzie și rezultatul pe clase

Notebookul construiește o matrice de confuzie de dimensiune `(10, 10)`:

- linia reprezintă clasa reală;
- coloana reprezintă clasa prezisă;
- diagonala conține predicțiile corecte;
- celelalte poziții descriu confuziile dintre clase.

De exemplu, valoarea `confusion[0, 1] = 17` înseamnă că 17 exemple din clasa reală `0` au fost prezise ca fiind din clasa `1`.

Suma diagonalei este 5.550, deci:

$$
\frac{5550}{5999}\times100\approx92.5154\%.
$$

Pentru fiecare clasă se calculează și recall:

$$
\text{recall}_k=\frac{\text{exemple din clasa }k\text{ prezise corect}}
{\text{toate exemplele reale din clasa }k}.
$$

De exemplu, clasa `3` are 576 de predicții corecte din 592, adică aproximativ 97,30%. Clasa `9` are 474 din 542, adică aproximativ 87,45%. Scorul global ascunde aceste diferențe, iar matricea de confuzie le face vizibile.

## 17. Reantrenarea pentru predicțiile finale

După selecție, configurația este fixată și modelul este antrenat **de la zero** pe toate cele 60.000 de exemple etichetate:

```python
final_config = {**CONFIG, "epochs": best_epoch}
```

Cum `best_epoch` este 48, această antrenare durează 48 de epoci. Funcția creează parametri noi, inițializați cu zero; nu continuă direct din `W_validation` și `b_validation`.

Valoarea `schedule_epochs` rămâne **240**. Prin urmare, se folosesc primele 48 de rate de învățare din programul original, fără a comprima tot programul cosinus în 48 de epoci. Rata din ultima epocă a reantrenării este aproximativ `0.13694`.

Modelul final folosește mai multe exemple pentru învățare, inclusiv fostele exemple de validare. Din acest motiv, scorul **92,5154% aparține modelului de selecție**, antrenat pe 54.001 exemple, nu reprezintă o evaluare independentă a modelului final `W_final`, `b_final`.

## 18. Predicțiile pentru test și exportul CSV

Cele 15.000 de exemple de test trec prin aceeași funcție `preprocess`. Calculăm apoi:

```python
test_predictions = (X_test_processed @ W_final + b_final).argmax(axis=1)
```

Softmax nu mai este necesar dacă vrem doar clasa câștigătoare: în aceeași linie, scorul maxim produce și probabilitatea softmax maximă.

ID-urile sunt citite din `sample_submission.csv`, în ordinea lor originală. Rezultatul este salvat în [submission.csv](submission.csv), cu antetul:

```csv
ID,target
```

Fiecare dintre cele 15.000 de linii de date conține ID-ul exemplului și clasa prezisă. Verificările confirmă numărul de linii, unicitatea ID-urilor, păstrarea ordinii și faptul că predicțiile sunt între 0 și 9.

## 19. Salvarea modelului și verificarea fișierelor

Fișierul [perceptron_model.npz](perceptron_model.npz) conține:

| Cheie | Ce salvează |
|---|---|
| `W`, `b` | Parametrii modelului final, antrenat pe toate datele etichetate |
| `pixel_power` | Exponentul preprocesării, `0.5` |
| `input_norm` | Norma țintă a intrărilor, `7.0` |
| `classes` | Clasele `0`–`9` |
| `selected_epoch` | Numărul de epoci selectat, `48` |
| `selection_validation_accuracy` | Scorul de validare obținut înainte de reantrenarea finală |

Preprocesarea este parte din soluție: parametrii `W` și `b` nu trebuie aplicați direct valorilor brute `0`–`255`.

Notebookul recitește modelul salvat și verifică dacă reproduce predicțiile pentru primele 128 de exemple de test. Recitește și CSV-ul, comparând toate ID-urile și predicțiile cu valorile din memorie.

Aceste verificări confirmă că fișierele exportate păstrează rezultatul calculat.

## 20. Cum rulezi și cum interpretezi rezultatul

Păstrează notebookul în directorul `Lab03`, alături de folderul `nn-2026-fii-homework-1`, care trebuie să conțină `train.npz`, `test.npz` și `sample_submission.csv`.

Deschide notebookul într-un mediu Python cu NumPy și execută **Restart Kernel → Run All**. Celulele trebuie rulate în ordine, deoarece funcțiile și variabilele dintr-o celulă sunt folosite ulterior. La final, `submission.csv` și `perceptron_model.npz` sunt regenerate în directorul de lucru.

Pragul de **92,5% a fost depășit pe validarea folosită la selecție**. Setul Kaggle nu conține etichete disponibile local, deci nu putem calcula accuracy pentru cele 15.000 de predicții și nu putem garanta același scor pe acel set. Fișierul `submission.csv` este pregătit pentru încărcare, dar notebookul nu îl trimite automat pe Kaggle.
