# Assignment 2 — explicația matematică a soluției Toma

Acest document explică cerința din [Assignment2.pdf](Assignment2.pdf) și implementarea exactă din [nn-2026-homework-2-toma.ipynb](nn-2026-homework-2-toma.ipynb). Scopul este să poți justifica fiecare transformare, fiecare formulă și fiecare actualizare a parametrilor, inclusiv la o discuție cu profesorul.

**Ideea centrală:** fiecare imagine este transformată într-un vector cu 784 de componente. Modelul produce 10 scoruri, softmax le transformă în probabilități, iar antrenarea modifică ponderile și biasurile pentru a crește probabilitatea clasei corecte. Nu există straturi ascunse.

În execuția salvată în notebook, modelul ales este cel de la **epoca 83**, cu **5.552 de clasificări corecte din 6.000**, adică **92,5333% accuracy pe validare**. Aceste rezultate aparțin acestei soluții și acestei împărțiri a datelor.

## 1. Ce cere tema și ce model implementează soluția

PDF-ul pornește de la perceptronul binar:

$$
z=w^Tx+b,\qquad
\hat y=\begin{cases}0,&z\leq 0,\\1,&z>0.\end{cases}
$$

Un astfel de neuron decide de ce parte a unui hiperplan se află exemplul. Vectorul $w$ determină orientarea hiperplanului, iar $b$ îi modifică poziția.

Tema cere apoi un model cu **784 de intrări și 10 ieșiri**, implementat cu NumPy. Soluția calculează zece scoruri afine și aplică softmax. Denumirea matematică precisă este **regresie logistică multinomială**, numită și **clasificator softmax**. Poate fi privit ca un singur strat de 10 neuroni cu activare softmax comună.

Diferența față de perceptronul cu prag este relevantă: pragul produce direct o decizie discretă și nu permite această antrenare obișnuită prin derivate. Softmax produce probabilități diferențiabile, care pot fi folosite într-o funcție de pierdere.

Cele 10 ieșiri nu sunt zece probleme binare complet independente. Numitorul softmax le leagă între ele: dacă probabilitatea unei clase crește, suma probabilităților celorlalte trebuie să scadă.

## 2. Notații și dimensiuni

Vom folosi următoarele notații, pentru a evita ambiguitatea dintre etichete și probabilități:

| Simbol | Dimensiune | Semnificație |
|---|---|---|
| $N$ | scalar | Numărul de exemple dintr-un set |
| $m$ | scalar | Numărul de exemple din batch-ul curent |
| $d=784$ | scalar | Numărul de caracteristici de intrare |
| $K=10$ | scalar | Numărul de clase |
| $X$ | $m\times d$ | Matricea intrărilor preprocesate; un exemplu pe linie |
| $y$ | $m$ | Etichetele întregi, între 0 și 9 |
| $T$ | $m\times K$ | Etichetele în reprezentare one-hot |
| $W$ | $d\times K$ | Matricea ponderilor antrenabile |
| $b$ | $K$ | Vectorul biasurilor antrenabile |
| $Z$ | $m\times K$ | Scorurile, numite și logits |
| $P$ | $m\times K$ | Probabilitățile produse de softmax |
| $L$ | scalar | Pierderea medie pe un batch sau pe un set |
| $\eta$ | scalar | Rata de învățare, `learning_rate` |

Indicii folosiți sunt $i$ pentru exemplu, $j$ pentru caracteristica de intrare și $k$ pentru clasă. Clasele sunt indexate de la 0 la 9, ca în Python.

Numărul total de parametri este:

$$
\underbrace{784\cdot 10}_{W}+\underbrace{10}_{b}=7.850.
$$

Preprocesarea, softmax și alegerea clasei prin `argmax` nu introduc parametri antrenabili suplimentari.

## 3. Harta notebook-ului

Notebook-ul are opt celule de cod. Aici le numerotăm de la 1, în ordinea în care apar în fișier.

| Celula | Ce face | Rol matematic sau practic |
|---|---|---|
| 1 | Importuri și limitarea firelor BLAS | Pregătește calculul numeric |
| 2 | Citește datele și separă antrenarea de validare | Definește exemplele folosite la învățare și selecție |
| 3 | Definește și aplică `normalize` | Transformă pixelii în caracteristici |
| 4 | Definește `softmax`, `forward`, `cross_entropy`, `update`, `predict`, `evaluate` | Implementează modelul și gradientul |
| 5 | Definește `train` | Organizează actualizările pe batch-uri și epoci |
| 6 | Apelează `train` | Învață parametrii și returnează modelul selectat |
| 7 | Evaluează modelul selectat | Calculează loss și accuracy |
| 8 | Scrie `submission_toma.csv` | Produce predicțiile pentru test |

NumPy efectuează calculele modelului. `train_test_split` din scikit-learn este folosit numai pentru împărțirea datelor, iar pandas pentru fișierul CSV. Nu se folosește un clasificator preimplementat și nici diferențiere automată.

`OPENBLAS_NUM_THREADS="1"` și `threadpool_limits(limits=1, user_api="blas")` limitează paralelizarea operațiilor numerice. Ele nu schimbă formulele modelului; influențează execuția. Limitarea la un fir poate evita costul administrării mai multor fire pentru aceste matrici cu numai 10 coloane la ieșire.

## 4. Datele și împărțirea lor

Arhiva `train.npz` conține 60.000 de exemple etichetate, fiecare cu 784 de valori. În fișierele locale, pixelii au tipul `uint8` și valori între 0 și 255, iar etichetele sunt întregi între 0 și 9. Arhiva `test.npz` conține 15.000 de exemple și nu conține etichete.

Numărul $784=28\cdot28$ corespunde numărului de pixeli dintr-o imagine de $28\times28$. Pentru model contează vectorul rezultat: nu există convoluții sau operații care să trateze explicit vecinătatea dintre pixeli.

Împărțirea este:

```python
X_train, X_val, y_train, y_val = train_test_split(
    images, labels, test_size=0.1, random_state=1, stratify=labels
)
```

Rezultă:

| Set | Număr de exemple | Utilizare |
|---|---:|---|
| Antrenare | 54.000 | Calculează gradientul și modifică $W,b$ |
| Validare | 6.000 | Evaluează și selectează modelul dintre epoci |
| Test | 15.000 | Primește predicții pentru fișierul final |

`stratify=labels` păstrează aproximativ proporțiile claselor în cele două subseturi. Clasele nu au exact același număr de exemple, deci stratificarea nu înseamnă că toate clasele devin egale numeric.

`random_state=1` controlează alegerea exemplelor din cele două subseturi. Mai târziu, `seed=42` controlează separat inițializarea parametrilor și amestecarea batch-urilor.

Validarea nu intră în formulele gradientului. Totuși, este folosită la selecția epocii, deci influențează indirect modelul returnat. Scorul de validare nu trebuie confundat cu un scor pe un test complet independent de selecție.

## 5. Preprocesarea: ce face exact `normalize`

```python
def normalize(pixels):
    values = np.sqrt(pixels.astype(np.float32) / 255.0)
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    return values * (7.0 / np.maximum(lengths, 1e-8))
```

Sunt trei operații distincte: conversia și scalarea pixelilor, rădăcina pătrată, apoi normalizarea normei fiecărei imagini.

### 5.1. Din întregi în numere reale

Pentru un pixel brut $r_j\in[0,255]$:

$$
u_j=\frac{r_j}{255}\in[0,1].
$$

`astype(np.float32)` permite calcule cu numere reale și folosește mai puțină memorie decât `float64`. Ponderile și biasurile sunt, de asemenea, inițializate ca `float32`.

Nu se calculează o medie și o deviație standard. Această preprocesare nu este standardizare de forma $(x-\mu)/\sigma$.

### 5.2. Rădăcina pătrată

Se aplică separat fiecărei componente:

$$
v_j=\sqrt{u_j}.
$$

De exemplu:

| Intensitate normalizată $u_j$ | După rădăcină, $v_j$ |
|---:|---:|
| 0 | 0 |
| 0,04 | 0,2 |
| 0,25 | 0,5 |
| 1 | 1 |

Pentru $0<u<1$, avem $\sqrt u>u$. Intensitățile slabe primesc astfel o importanță relativă mai mare față de intensitățile puternice. De exemplu, raportul $0,25/1$ devine $0,5/1$.

Transformarea este neliniară în pixelii inițiali. Ea este fixată de autorul soluției, nu învățată în timpul antrenării. Posibila îmbunătățire a preciziei se verifică experimental; nu este o consecință garantată a formulei.

### 5.3. Norma euclidiană și scalarea la 7

Pentru fiecare imagine se calculează:

$$
s=\|v\|_2=\sqrt{\sum_{j=1}^{784}v_j^2},
\qquad
x_j=\frac{7v_j}{\max(s,10^{-8})}.
$$

Pentru un exemplu nenul din datele cu pixeli întregi, $s>10^{-8}$, deci:

$$
\|x\|_2
=\left\|\frac{7v}{\|v\|_2}\right\|_2
=7.
$$

Un vector complet nul rămâne nul. Pentru intrări reale arbitrare cu normă pozitivă, dar mai mică decât $10^{-8}$, formula nu ar mai produce exact norma 7; pragul este o protecție numerică.

`axis=1` înseamnă că norma se calculează pe componentele fiecărui exemplu. `keepdims=True` păstrează forma `(m, 1)`, astfel încât fiecare linie să fie înmulțită cu propriul factor prin broadcasting.

După această operație, componentele **nu mai sunt garantat în intervalul $[0,1]$**. Dacă un vector are o singură componentă nenulă, aceasta devine 7. Pentru aceste intrări nenegative, fiecare componentă finală este între 0 și 7.

### 5.4. O simplificare utilă a formulei

Pentru o imagine nenulă, în afara ramurii de protecție numerică:

$$
\|v\|_2
=\sqrt{\sum_j\frac{r_j}{255}}
=\sqrt{\frac{\sum_j r_j}{255}}.
$$

Prin urmare:

$$
x_j
=7\frac{\sqrt{r_j/255}}{\sqrt{\sum_l r_l/255}}
=7\sqrt{\frac{r_j}{\sum_l r_l}}.
$$

Factorul 255 se simplifică în expresia finală. Codul păstrează pașii expliciți de scalare, transformare și normalizare.

Mai mult:

$$
\frac{x_j^2}{49}=\frac{r_j}{\sum_l r_l}.
$$

Așadar, pătratul componentei normalizate, împărțit la 49, reprezintă ponderea intensității pixelului în intensitatea totală a imaginii.

Dacă toți pixelii unei imagini sunt înmulțiți cu aceeași constantă pozitivă, fără saturare sau rotunjiri, rezultatul preprocesării rămâne același. Se păstrează distribuția relativă a intensităților și se pierde informația despre scara globală a acestora.

### 5.5. De ce 7 și ce efect are asupra învățării

Valoarea 7 este o alegere de scară, adică un hiperparametru fix. Nu este impusă de softmax sau de teorema perceptronului.

Scara intrărilor influențează scorurile $XW$ și gradientul ponderilor. Pentru un singur exemplu, gradientul lui $W$ va fi produsul exterior $x(p-t)^T$. Norma sa Frobenius este:

$$
\|x(p-t)^T\|_F=\|x\|_2\|p-t\|_2.
$$

Normalizarea controlează astfel unul dintre factorii care determină mărimea actualizării. Scara intrărilor și learning rate-ul trebuie privite împreună.

Preprocesarea se aplică identic pe antrenare, validare și test. Fiecare imagine este procesată separat; nu se estimează statistici comune din setul de test.

## 6. Forward propagation: calculul scorurilor

```python
def forward(X, W, b):
    return softmax(X @ W + b)
```

Pentru exemplul $i$ și clasa $k$:

$$
z_{ik}=\sum_{j=1}^{784}X_{ij}W_{jk}+b_k.
$$

În formă matricială:

$$
Z=XW+\mathbf{1}_m b^T.
$$

În NumPy nu trebuie construită matricea $\mathbf{1}_m b^T$: adunarea lui `b`, cu forma `(10,)`, îl repetă implicit pe fiecare linie.

Dimensiunile confirmă operația:

$$
(m\times784)(784\times10)+(m\times10)=m\times10.
$$

Coloana $W_{:,k}$ conține ponderile clasei $k$. O pondere pozitivă face ca o caracteristică pozitivă să crească scorul acelei clase; o pondere negativă îl scade. Efectul asupra probabilității depinde însă și de scorurile celorlalte clase.

Biasul este scorul de bază al clasei când intrarea este zero. Fără bias, frontiera dintre două clase în spațiul caracteristicilor ar trebui să treacă prin origine.

Scorurile $z_{ik}$ pot fi orice numere reale. Nu sunt încă probabilități și nu trebuie să aibă suma 1.

## 7. Softmax: de la scoruri la probabilități

Pentru un singur exemplu:

$$
p_k=\frac{e^{z_k}}{\sum_{l=0}^{9}e^{z_l}}.
$$

În aritmetică exactă, fiecare probabilitate este strict pozitivă și:

$$
\sum_{k=0}^{9}p_k=1.
$$

Exponențiala transformă scorurile în valori pozitive, iar împărțirea la sumă le normalizează. Pentru două clase:

$$
\frac{p_k}{p_l}=e^{z_k-z_l},
\qquad
\log\frac{p_k}{p_l}=z_k-z_l.
$$

Contează diferențele dintre scoruri, nu nivelul lor comun. O diferență de 2 între scoruri înseamnă un raport al probabilităților de $e^2\approx7,389$.

### 7.1. Stabilitatea numerică

Implementarea este:

```python
def softmax(scores):
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)
```

Pentru orice constantă $c$ comună tuturor claselor unui exemplu:

$$
\frac{e^{z_k-c}}{\sum_l e^{z_l-c}}
=\frac{e^{-c}e^{z_k}}{e^{-c}\sum_l e^{z_l}}
=p_k.
$$

Se alege $c=\max_k z_k$. Toate scorurile deplasate sunt cel mult zero, deci exponențialele sunt cel mult 1. Cel puțin una este $e^0=1$, astfel încât numitorul nu este zero pentru scoruri finite.

Exemplu: pentru scorurile $(1000,1001,999)$, calculul direct al exponențialelor poate depăși domeniul numeric. După scăderea maximului avem $(-1,0,-2)$ și obținem aproximativ:

$$
p=(0,2447,\ 0,6652,\ 0,0900).
$$

Exponențialele unor scoruri foarte negative pot deveni zero prin underflow. Deplasarea rezolvă problema overflow-ului, dar nu face precizia numerelor în virgulă mobilă infinită.

### 7.2. De ce putem clasifica prin `argmax`

Exponențiala este strict crescătoare, iar numitorul softmax este comun tuturor claselor. Prin urmare:

$$
\arg\max_k p_k=\arg\max_k z_k.
$$

Funcția `predict` returnează aceste clase:

```python
return forward(X, W, b).argmax(axis=1)
```

La inferență s-ar putea folosi direct `(X @ W + b).argmax(axis=1)` pentru a evita calcularea softmax. În antrenare avem nevoie de probabilități pentru gradient.

În cazul unei egalități, `np.argmax` alege primul indice maxim. Probabilitățile reprezintă estimările modelului; o probabilitate mare nu garantează că predicția este corectă.

## 8. Funcția de pierdere: cross-entropy

### 8.1. Reprezentarea one-hot

Eticheta $y_i$ este un întreg. În formule o reprezentăm printr-un vector:

$$
T_{ik}=\begin{cases}1,&k=y_i,\\0,&k\neq y_i.\end{cases}
$$

De exemplu, pentru clasa 3:

$$
t=(0,0,0,1,0,0,0,0,0,0).
$$

Notebook-ul nu construiește explicit întreaga matrice $T$, dar efectuează operațiile echivalente prin indexare.

### 8.2. Pierderea unui exemplu

Cross-entropy dintre țintă și predicție este:

$$
\ell_i=-\sum_{k=0}^{9}T_{ik}\log P_{ik}.
$$

Cum doar componenta clasei corecte are ținta 1:

$$
\ell_i=-\log P_{i,y_i}.
$$

Este folosit logaritmul natural. Dacă modelul atribuie clasei corecte o probabilitate mare, pierderea este mică:

| Probabilitatea clasei corecte | Pierderea $-\log p$ |
|---:|---:|
| 0,9 | aproximativ 0,1054 |
| 0,5 | aproximativ 0,6931 |
| 0,1 | aproximativ 2,3026 |
| 0,01 | aproximativ 4,6052 |

O greșeală foarte sigură poate avea o pierdere foarte mare. Dacă toate cele 10 clase au probabilitate 0,1, pierderea este $\log10\approx2,3026$.

### 8.3. Media pe batch și implementarea

$$
L=\frac1m\sum_{i=1}^{m}\ell_i
=-\frac1m\sum_{i=1}^{m}\log P_{i,y_i}.
$$

```python
correct = probabilities[np.arange(len(labels)), labels]
return -np.log(np.clip(correct, 1e-12, 1.0)).mean()
```

Indexarea avansată selectează perechile `(0, labels[0])`, `(1, labels[1])` și așa mai departe. Obținem câte o probabilitate a clasei corecte pentru fiecare exemplu.

`clip` evită calcularea lui $\log0$. Probabilitățile mai mici decât $10^{-12}$ sunt înlocuite cu $10^{-12}$ pentru raportarea pierderii. Pierderea raportată pe un exemplu este astfel plafonată la aproximativ $27,631$.

**Precizare matematică:** gradientul din `update` este cel al cross-entropy standard cu softmax, fără această tăiere. Dacă pragul `clip` devine activ, gradientul implementat nu este derivata exactă a expresiei tăiate folosite la raportare. Pentru probabilități aflate în interiorul intervalului, formulele coincid.

### 8.4. De ce această pierdere are sens probabilistic

Presupunând exemple independente condiționat de intrări și parametri, probabilitatea etichetelor observate este:

$$
\mathcal{L}(W,b)=\prod_{i=1}^{N}P(y_i\mid x_i;W,b).
$$

Maximizarea acestei verosimilități este echivalentă cu maximizarea logaritmului ei. Schimbând semnul și împărțind la $N$, obținem exact cross-entropy medie:

$$
-\frac1N\log\mathcal{L}(W,b)
=-\frac1N\sum_i\log P_{i,y_i}.
$$

Antrenarea caută astfel parametrii care atribuie probabilități mari etichetelor observate.

Din perspectiva teoriei informației, $H(t,p)=H(t)+D_{KL}(t\|p)$. Pentru ținte one-hot, $H(t)=0$, deci cross-entropy coincide cu divergența KL de la ținta certă la distribuția prezisă, folosind convenția $0\log0=0$.

### 8.5. Forma log-sum-exp

Înlocuind probabilitatea softmax în pierdere:

$$
\ell=-z_y+\log\left(\sum_k e^{z_k}\right).
$$

O evaluare stabilă direct din scoruri ar folosi:

$$
\ell=-(z_y-c)+\log\left(\sum_k e^{z_k-c}\right),
\qquad c=\max_k z_k.
$$

Aceasta explică de unde vine gradientul și cum s-ar putea evita tăierea probabilităților. Notebook-ul folosește însă varianta explicită softmax urmată de `log` și `clip`.

## 9. Backward propagation: derivarea completă a gradientului

Aceasta este partea centrală a matematicii temei. Trebuie să aflăm cum se schimbă pierderea când modificăm fiecare pondere și fiecare bias.

### 9.1. Derivata, gradientul și regula lanțului

Derivata $\partial L/\partial W_{jk}$ măsoară variația locală a pierderii când modificăm doar parametrul $W_{jk}$. Toate aceste derivate, puse într-o matrice cu aceeași formă ca $W$, formează gradientul $\nabla_W L$.

Dependențele sunt:

$$
(W,b)\longrightarrow Z\longrightarrow P\longrightarrow L.
$$

Regula lanțului permite propagarea derivatelor în sens invers. Nu trebuie să derivăm `argmax`: acesta este folosit doar pentru predicții și evaluare, nu pentru funcția de pierdere antrenată.

### 9.2. Derivata softmax

Pentru un exemplu, notăm $S=\sum_l e^{z_l}$, astfel încât $p_k=e^{z_k}/S$.

Derivăm în raport cu scorul $z_j$ folosind regula câtului:

$$
\frac{\partial p_k}{\partial z_j}
=\frac{\delta_{kj}e^{z_k}S-e^{z_k}e^{z_j}}{S^2}
=p_k(\delta_{kj}-p_j),
$$

unde $\delta_{kj}=1$ pentru $k=j$ și 0 în rest. Separat:

$$
\frac{\partial p_k}{\partial z_k}=p_k(1-p_k),
\qquad
\frac{\partial p_k}{\partial z_j}=-p_kp_j\quad(k\neq j).
$$

Creșterea scorului unei clase îi crește propria probabilitate și scade probabilitățile celorlalte clase.

Toate aceste derivate formează Jacobianul softmax:

$$
J_{\text{softmax}}=\operatorname{diag}(p)-pp^T.
$$

### 9.3. Combinarea cu derivata cross-entropy

Pentru pierderea $\ell=-\sum_k t_k\log p_k$:

$$
\frac{\partial\ell}{\partial p_k}=-\frac{t_k}{p_k}.
$$

Aplicăm regula lanțului:

$$
\begin{aligned}
\frac{\partial\ell}{\partial z_j}
&=\sum_k\frac{\partial\ell}{\partial p_k}
             \frac{\partial p_k}{\partial z_j}\\
&=\sum_k\left(-\frac{t_k}{p_k}\right)p_k(\delta_{kj}-p_j)\\
&=-\sum_k t_k\delta_{kj}+p_j\sum_k t_k\\
&=-t_j+p_j.
\end{aligned}
$$

Ultima egalitate folosește $\sum_k t_k=1$. Obținem formula esențială:

$$
\boxed{\nabla_z\ell=p-t.}
$$

Aceeași formulă se obține mai rapid din forma log-sum-exp:

$$
\frac{\partial}{\partial z_j}
\left[-z_y+\log\left(\sum_k e^{z_k}\right)\right]
=-\mathbb{1}[j=y]+\frac{e^{z_j}}{\sum_k e^{z_k}}
=p_j-t_j.
$$

În cod, nu se construiește Jacobianul softmax pentru fiecare exemplu. Compoziția softmax + cross-entropy permite calcularea directă a acestei diferențe.

### 9.4. Ce înseamnă semnul lui $p-t$

Pentru clasa corectă, $t_y=1$, deci $p_y-1\leq0$. Pentru celelalte clase, $t_k=0$, deci diferența este $p_k\geq0$.

Când scădem gradientul, tindem să mărim scorul clasei corecte și să micșorăm scorurile celorlalte clase pentru exemplul respectiv. Un model care atribuie deja probabilitate apropiată de 1 clasei corecte produce o actualizare mică.

Pentru fiecare exemplu:

$$
\sum_k(p_k-t_k)=1-1=0.
$$

Această sumă nulă reflectă faptul că adăugarea aceleiași constante tuturor scorurilor nu schimbă distribuția softmax.

### 9.5. Derivata față de o pondere

Scorul clasei $k$ este:

$$
z_k=\sum_jx_jW_{jk}+b_k.
$$

Prin urmare:

$$
\frac{\partial z_k}{\partial W_{jk}}=x_j,
\qquad
\frac{\partial\ell}{\partial W_{jk}}
=\frac{\partial\ell}{\partial z_k}
  \frac{\partial z_k}{\partial W_{jk}}
=x_j(p_k-t_k).
$$

Pentru un exemplu și un vector $x$ scris ca vector coloană:

$$
\nabla_W\ell=x(p-t)^T.
$$

Este un **produs exterior**, care produce o matrice $784\times10$, nu un produs scalar. Fiecare caracteristică este combinată cu eroarea fiecărei clase.

### 9.6. Derivata față de bias

Deoarece $\partial z_k/\partial b_k=1$:

$$
\frac{\partial\ell}{\partial b_k}=p_k-t_k.
$$

Biasul primește eroarea clasei fără înmulțirea cu o caracteristică de intrare.

### 9.7. Trecerea la un batch

Pierderea din notebook este media pe $m$ exemple. Derivata unei medii este media derivatelor:

$$
\frac{\partial L}{\partial W_{jk}}
=\frac1m\sum_{i=1}^{m}X_{ij}(P_{ik}-T_{ik}).
$$

Definim $E=P-T$. Atunci:

$$
\boxed{\nabla_WL=\frac1mX^TE},
\qquad
\boxed{\nabla_bL=\frac1m\sum_{i=1}^{m}E_{i,:}}.
$$

Verificarea dimensiunilor:

$$
X^TE:\quad(784\times m)(m\times10)=784\times10.
$$

Media lui $E$ pe axa exemplelor produce 10 valori, exact forma lui $b$.

Strict, gradientul pierderii medii față de $Z$ este $E/m$. Variabila `error` din cod conține $E$, fără factorul $1/m$; împărțirea se aplică mai târziu, în formulele actualizărilor. Nu trebuie împărțit de două ori.

### 9.8. De ce scădem gradientul

Pentru parametrii reuniți într-un vector $\theta$ și o modificare mică $\Delta\theta$, aproximarea de ordinul întâi este:

$$
L(\theta+\Delta\theta)
\approx L(\theta)+\nabla L(\theta)^T\Delta\theta.
$$

Dacă alegem $\Delta\theta=-\eta\nabla L(\theta)$:

$$
L(\theta-\eta\nabla L)
\approx L(\theta)-\eta\|\nabla L\|_2^2.
$$

Pentru un pas suficient de mic, aceasta justifică direcția de scădere. Un pas prea mare poate crește pierderea, iar un gradient calculat pe un mini-batch nu garantează scăderea imediată a pierderii pe întregul set sau pe validare.

Actualizările sunt:

$$
\boxed{W\leftarrow W-\eta\frac{X^T(P-T)}m},
$$

$$
\boxed{b\leftarrow b-\eta\operatorname{mean}_{i}(P-T)}.
$$

## 10. Cum implementează `update` formulele

```python
def update(X, y, W, b, probabilities, learning_rate):
    error = probabilities.copy()
    error[np.arange(len(y)), y] -= 1
    W -= learning_rate * (X.T @ error / len(y))
    b -= learning_rate * error.mean(axis=0)
    return W, b
```

Prima linie copiază probabilitățile. Pe fiecare linie se scade apoi 1 doar din coloana clasei corecte. Aceasta construiește exact $E=P-T$, fără o matrice one-hot separată.

Exemplu cu trei clase, doar pentru ilustrare:

$$
p=(0,2,\ 0,5,\ 0,3),\qquad y=1,
$$

$$
t=(0,\ 1,\ 0),\qquad p-t=(0,2,\ -0,5,\ 0,3).
$$

`X.T @ error` însumează contribuțiile tuturor exemplelor la gradientul ponderilor, iar împărțirea la `len(y)` face media. `error.mean(axis=0)` face media separat pentru fiecare clasă.

Împărțirea la mărimea reală a batch-ului este importantă inclusiv pentru ultimul batch, care poate avea mai puține exemple.

`W -= ...` și `b -= ...` modifică matricile în loc. Returnarea lor permite atribuirea explicită din bucla de antrenare, dar actualizarea s-a produs deja asupra obiectelor respective.

Pentru a calcula gradientul, nu este obligatoriu ca programul să calculeze și valoarea scalară a pierderii în fiecare batch. Formula analitică permite actualizarea directă din $X$, $P$ și $y$. Acesta este motivul pentru care bucla de antrenare nu apelează `cross_entropy` înainte de fiecare `update`.

### 10.1. Legătura cu formulele din PDF

PDF-ul scrie actualizarea cu un plus și cu diferența `Target - y`. În notațiile noastre:

$$
-\eta(P-T)=+\eta(T-P).
$$

Cele două forme au același semn efectiv. Totuși, **gradientul** față de scoruri este $P-T$; $T-P$ este opusul gradientului, adică direcția de coborâre înainte de aplicarea celorlalți factori.

Mai trebuie urmărită orientarea matricilor. Pentru $W$ cu forma cerută în problemă, $784\times10$, actualizarea unui exemplu este:

$$
W\leftarrow W+\eta x(t-p)^T.
$$

Produsul $(t-p)x^T$ din prezentarea PDF-ului are forma $10\times784$ când vectorii sunt coloane; el corespunde convenției transpuse pentru matricea ponderilor. În implementare, dimensiunile fixează fără ambiguitate formula corectă: `X.T @ error`.

### 10.2. Un pas numeric complet, pe un model mic

Folosim două caracteristici și trei clase pentru ca toate calculele să fie vizibile. Alegem:

$$
x=(1,2)^T,\qquad y=1,\qquad W=0,\qquad b=0,\qquad\eta=0,1.
$$

Toate scorurile sunt zero, deci $p=(1/3,1/3,1/3)^T$ și pierderea inițială este $\log3\approx1,0986$.

Eroarea este:

$$
e=p-t=(1/3,-2/3,1/3)^T.
$$

Gradienții sunt:

$$
\nabla_W\ell=xe^T
=\begin{pmatrix}1/3&-2/3&1/3\\2/3&-4/3&2/3\end{pmatrix},
\qquad
\nabla_b\ell=e.
$$

După actualizare:

$$
W_{\text{nou}}=
\begin{pmatrix}
-0,03333&0,06667&-0,03333\\
-0,06667&0,13333&-0,06667
\end{pmatrix},
$$

$$
b_{\text{nou}}=(-0,03333,\ 0,06667,\ -0,03333)^T.
$$

Noile scoruri pentru același exemplu sunt aproximativ:

$$
z_{\text{nou}}=(-0,2,\ 0,4,\ -0,2)^T.
$$

Probabilitatea clasei corecte devine:

$$
p_1=\frac{e^{0,4}}{2e^{-0,2}+e^{0,4}}
=\frac{e^{0,6}}{2+e^{0,6}}
\approx0,4767.
$$

A crescut de la aproximativ 0,3333, iar pierderea a scăzut la aproximativ 0,7408. Acesta este efectul concret urmărit de actualizare.

## 11. Inițializarea parametrilor

```python
rng = np.random.default_rng(seed)
W = rng.normal(0, 0.01, (X_train.shape[1], 10)).astype(np.float32)
b = np.zeros(10, dtype=np.float32)
```

Fiecare pondere este extrasă din distribuția:

$$
W_{jk}\sim\mathcal N(0,0,01^2).
$$

Al doilea argument al lui `normal` este deviația standard, nu varianța. Biasurile pornesc de la zero.

Pentru un vector fix $x$ cu norma 7 și ponderi independente:

$$
\operatorname{Var}(z_k)
=\sum_jx_j^2\operatorname{Var}(W_{jk})
=49\cdot0,01^2=0,0049.
$$

Deviația standard a scorului inițial este aproximativ 0,07. Scorurile pornesc astfel relativ aproape de zero, iar probabilitățile tind să fie apropiate de distribuția uniformă, fără să fie exact egale.

Pentru acest singur strat softmax, inițializarea tuturor ponderilor cu zero ar permite totuși învățarea: țintele diferite produc gradienți diferiți între clase. Argumentul clasic „nu inițializăm toți neuronii identic, deoarece rămân simetrici” este esențial pentru neuronii ascunși din rețele multistrat, dar nu interzice inițializarea cu zero în această regresie logistică.

## 12. Mini-batch gradient descent și epocile

Setul de antrenare are 54.000 de exemple. La fiecare epocă:

```python
order = rng.permutation(len(y_train))
for start in range(0, len(order), batch_size):
    batch = order[start:start + batch_size]
    X_batch, y_batch = X_train[batch], y_train[batch]
    probabilities = forward(X_batch, W, b)
    W, b = update(X_batch, y_batch, W, b, probabilities, rate)
```

O **epocă** înseamnă o parcurgere completă a setului de antrenare. Un **batch** este un grup de exemple folosite împreună pentru o singură actualizare. O **iterație de actualizare** este un pas al buclei interioare.

Pentru `batch_size=64`:

$$
54.000=843\cdot64+48.
$$

Avem 843 de batch-uri complete și un ultim batch de 48 de exemple: **844 de actualizări pe epocă**. În 120 de epoci se fac:

$$
844\cdot120=101.280
$$

actualizări. Fiecare exemplu este folosit o dată în fiecare epocă, adică de 120 de ori în întreaga antrenare.

`rng.permutation` amestecă indicii fără repetare în cadrul unei epoci. Folosirea acelorași indici pentru `X_train` și `y_train` păstrează asocierea dintre imagine și etichetă.

Amestecarea evită o ordine fixă, eventual grupată pe clase, care ar putea orienta succesiv actualizările în direcții dezechilibrate.

Gradientul unui mini-batch aproximează gradientul întregului set. Pentru un subset uniform, la parametri fixați, media gradientului de batch are ca valoare așteptată gradientul complet. În bucla reală parametrii se schimbă după fiecare batch, iar batch-urile unei permutări nu sunt extrageri independente; justificarea rămâne aceea a unei estimări eficiente, cu variații de la un pas la altul.

Prin mediere, mărimea gradientului nu crește automat proporțional cu numărul de exemple din batch. Fără factorul $1/m$, schimbarea dimensiunii batch-ului ar schimba și scara efectivă a pasului.

## 13. Rata de învățare și reducerea ei în timp

```python
rate = learning_rate * 0.5 ** (epoch // 30)
```

`epoch` este indexat de la zero. Pentru valoarea inițială 0,1:

| Epoci afișate | `epoch` în cod | Learning rate |
|---|---|---:|
| 1–30 | 0–29 | 0,1 |
| 31–60 | 30–59 | 0,05 |
| 61–90 | 60–89 | 0,025 |
| 91–120 | 90–119 | 0,0125 |

La început, pașii mai mari permit o deplasare rapidă către parametri utili. Ulterior, pașii mai mici pot reduce oscilațiile și permit ajustări mai fine. Reducerea se face după un program fix, nu ca răspuns la loss-ul de validare.

Un learning rate prea mare poate produce oscilații sau creșterea pierderii. Unul prea mic poate necesita foarte multe epoci. Valoarea potrivită depinde și de preprocesare și de scara gradientului.

Nu se folosesc momentum, Adam sau regularizare explicită în această implementare.

## 14. Evaluarea și alegerea celui mai bun model

### 14.1. Accuracy și loss măsoară lucruri diferite

`evaluate` calculează:

$$
\operatorname{accuracy}
=\frac1N\sum_{i=1}^{N}\mathbb{1}
\left[\arg\max_k P_{ik}=y_i\right]
$$

și cross-entropy medie. Accuracy privește doar clasa cu probabilitatea maximă. Loss-ul privește și probabilitatea acordată clasei corecte.

De exemplu, două predicții corecte cu probabilitatea clasei corecte 0,51 și 0,99 contribuie identic la accuracy, dar au pierderi foarte diferite. Similar, loss-ul se poate îmbunătăți fără ca vreo clasă prezisă să se schimbe.

Accuracy este o funcție în trepte a parametrilor: rămâne constantă cât timp nu se schimbă clasa maximă și sare când se schimbă o decizie. De aceea, nu furnizează gradientul util de care avem nevoie pentru antrenare.

### 14.2. Comparația dintre epoci

```python
if (accuracy, -loss) > (best_accuracy, -best_loss):
    best_accuracy, best_loss = accuracy, loss
    best_W, best_b = W.copy(), b.copy()
    best_epoch = epoch + 1
```

Tuplele se compară lexicografic:

1. Este preferată epoca cu accuracy mai mare.
2. Dacă accuracy este identică, este preferat loss-ul mai mic, deoarece $-loss$ este mai mare.
3. Dacă ambele valori sunt identice, comparația strictă nu înlocuiește modelul deja păstrat.

Cu 6.000 de exemple, o predicție corectă suplimentară schimbă accuracy cu:

$$
\frac1{6000}\cdot100\%=0,016666\ldots
\text{ puncte procentuale}.
$$

`W.copy()` și `b.copy()` sunt necesare pentru a păstra valorile din acel moment. O atribuire simplă precum `best_W = W` ar păstra o referință la aceeași matrice, care ar continua să fie modificată în loc de `update`.

Se execută toate cele 120 de epoci. Prin urmare, aceasta este **selectarea celui mai bun model dintre epoci**, nu oprire timpurie propriu-zisă. Modelul returnat poate proveni dintr-o epocă anterioară ultimei.

## 15. Rezultatele concrete ale soluției

Notebook-ul afișează următorul parcurs, cu valorile rotunjite pentru jurnal:

| Epoca | Learning rate | Loss validare | Accuracy validare |
|---:|---:|---:|---:|
| 1 | 0,1 | 0,3952 | 89,65% |
| 20 | 0,1 | 0,2895 | 92,10% |
| 40 | 0,05 | 0,2824 | 92,42% |
| 60 | 0,05 | 0,2817 | 92,23% |
| 80 | 0,025 | 0,2800 | 92,47% |
| 100 | 0,0125 | 0,2797 | 92,48% |
| 120 | 0,0125 | 0,2795 | 92,45% |

Pentru modelul efectiv returnat:

| Indicator | Valoare |
|---|---:|
| Epoca selectată | 83 |
| Accuracy antrenare | 93,23%, afișată rotunjit |
| Accuracy validare | 92,5333% |
| Predicții corecte pe validare | 5.552 / 6.000 |
| Predicții greșite pe validare | 448 / 6.000 |
| Loss validare | 0,279869 |

Calculul exact al accuracy pe validare este:

$$
\frac{5552}{6000}=0,925333\ldots.
$$

Pragul de 92,5% verificat în notebook corespunde la 5.550 de exemple corecte. Modelul îl depășește cu două exemple. **Acest prag apare în notebook; nu este o cerință numerică explicită în PDF-ul furnizat.**

Epoca 120 are loss raportat mai mic decât epoca selectată, dar accuracy mai mică. Alegerea epocii 83 este corectă conform regulii implementate, care prioritizează accuracy.

Diferența dintre accuracy de antrenare și cea de validare este de aproximativ 0,70 puncte procentuale, folosind valorile afișate. Această diferență singură nu demonstrează nici absența supraînvățării, nici faptul că modelul ar fi optim. Selecția repetată pe același set de validare poate face scorul selectat mai optimist decât performanța pe date complet noi.

Ca interpretare suplimentară, dacă nu intervine tăierea probabilităților, atunci:

$$
e^{-L}
=\left(\prod_{i=1}^{N}P_{i,y_i}\right)^{1/N}.
$$

Pentru $L=0,279869$, rezultatul este aproximativ 0,756. Aceasta este **media geometrică** a probabilităților claselor corecte, nu accuracy și nici media lor aritmetică. Cu `clip`, identitatea se aplică probabilităților după tăiere.

## 16. Generarea fișierului de predicții

```python
predictions = predict(X_test, W, b)
submission = pd.read_csv(data_dir / "sample_submission.csv")
assert len(submission) == len(predictions)
submission["target"] = predictions
submission.to_csv("submission_toma.csv", index=False)
```

Se folosește modelul selectat la epoca 83, pe datele de test preprocesate cu aceeași funcție. Rezultatul conține 15.000 de clase întregi.

Fișierul exemplu furnizează structura și identificatorii. Coloana `target` este înlocuită cu predicțiile, în ordinea exemplelor din test. `index=False` împiedică adăugarea unei coloane suplimentare cu indexul pandas.

Verificarea `assert` confirmă egalitatea numărului de linii. Ea nu verifică separat semantica sau ordinea identificatorilor; codul presupune că șablonul și datele de test au ordinea corespunzătoare.

Nu se face o reantrenare pe toate cele 60.000 de exemple etichetate înainte de generarea fișierului. Nu se salvează nici un fișier separat cu ponderile în acest notebook. Rezultatul scris explicit pe disc este `submission_toma.csv`.

În lipsa etichetelor de test, accuracy pe test nu poate fi calculată local din aceste fișiere. Accuracy de 92,5333% este cea de validare.

## 17. Geometria clasificatorului și limitele sale

### 17.1. Frontiera dintre două clase

Modelul preferă clasa $a$ în fața clasei $b$ dacă $z_a>z_b$. Frontiera dintre ele satisface:

$$
x^TW_{:,a}+b_a=x^TW_{:,b}+b_b,
$$

adică:

$$
x^T(W_{:,a}-W_{:,b})+(b_a-b_b)=0.
$$

Aceasta este ecuația unui hiperplan în spațiul caracteristicilor preprocesate. Regiunea în care o clasă are scor maxim este intersecția semispațiilor în care scorul ei îl depășește pe al fiecărei alte clase.

Softmax este neliniar ca funcție a scorurilor, dar nu schimbă clasa maximă. Prin urmare, nu transformă aceste frontiere în frontiere neliniare în $x$.

Totuși, $x=\phi(r)$ este o transformare neliniară a pixelilor bruți $r$. Sistemul complet poate avea frontiere neliniare când este exprimat în coordonatele pixelilor inițiali. Formularea precisă este: **stratul antrenabil este liniar în caracteristicile preprocesate**, iar întregul flux include o preprocesare neliniară fixă.

### 17.2. Ce nu poate învăța acest model

Scorul unei clase este doar o sumă ponderată a celor 784 de componente. Modelul nu învață straturi intermediare care să construiască trăsături precum muchii, combinații de forme sau părți ale obiectelor.

Nu există mecanisme explicite de invarianță la translație sau rotație. Mutarea unei forme în imagine modifică pozițiile pixelilor și, implicit, ponderile cu care sunt combinați.

Aceste limite explică de ce mai multe epoci nu garantează eliminarea erorilor. Optimizarea poate îmbunătăți parametrii doar în familia de funcții pe care modelul o poate reprezenta.

### 17.3. De ce un strat ascuns cu activare ar schimba situația

Un model de forma:

$$
h=\operatorname{ReLU}(x^TW_1+b_1),
\qquad
z=hW_2+b_2
$$

poate învăța caracteristici neliniare și frontiere mai complexe. Acesta nu este modelul notebook-ului.

Doar adăugarea unor straturi liniare, fără o activare neliniară între ele, nu este suficientă:

$$
(x^TW_1+b_1)W_2+b_2
=x^T(W_1W_2)+(b_1W_2+b_2).
$$

Expresia rămâne o singură transformare afină.

## 18. Proprietăți matematice mai avansate

Această secțiune este utilă pentru întrebări suplimentare ale profesorului; implementarea de bază poate fi înțeleasă din secțiunile anterioare.

### 18.1. Convexitatea pierderii

Pentru un exemplu, cross-entropy standard este:

$$
\ell(z)=\log\left(\sum_ke^{z_k}\right)-z_y.
$$

Hessiana ei față de scoruri este Jacobianul softmax:

$$
H=\operatorname{diag}(p)-pp^T.
$$

Pentru orice vector $v$:

$$
v^THv
=\sum_kp_kv_k^2-\left(\sum_kp_kv_k\right)^2
\geq0.
$$

Expresia este varianța valorilor $v_k$ sub distribuția $p$, deci este nenegativă. Hessiana este pozitiv semidefinită, iar pierderea este convexă în scoruri.

Scorurile depind afin de $W,b$, iar media funcțiilor convexe este convexă. Așadar, **obiectivul standard de antrenare este convex în $W,b$**, pentru caracteristicile deja fixate.

Preprocesarea neliniară nu strică această proprietate, deoarece nu are parametri pe care îi optimizăm. Afirmația despre convexitate se referă la cross-entropy standard, nu la funcția plafonată cu `clip` pentru raportare.

Convexitatea nu garantează că 120 de epoci de mini-batch gradient descent cu acest program de pași ating exact optimul. Nu garantează nici accuracy de validare maximă: obiectivul optimizat este loss-ul de antrenare.

### 18.2. De ce parametrii nu sunt neapărat unici

Adăugăm același vector $u$ fiecărei coloane a lui $W$ și aceeași constantă $c$ fiecărui bias:

$$
W'_{:,k}=W_{:,k}+u,
\qquad b'_k=b_k+c.
$$

Atunci fiecare scor primește același adaos pentru exemplul curent:

$$
z'_k=z_k+x^Tu+c.
$$

Softmax rămâne neschimbat. Parametri diferiți pot reprezenta exact aceleași probabilități. În general, nu putem afirma că soluția optimă este unică.

Din $\sum_k E_{ik}=0$ rezultă și că, în aritmetică exactă, suma gradientelor pe clase este zero pentru fiecare caracteristică. Actualizările nu schimbă componenta comună tuturor coloanelor lui $W$ și nici suma biasurilor; pot apărea mici abateri numerice în `float32`.

### 18.3. Date separabile și regularizare

Dacă exemplele de antrenare sunt strict separabile de acest clasificator, este posibil ca pierderea să tindă spre zero când mărim fără limită scara unor parametri separatori. Într-un asemenea caz, infimul pierderii nu este atins la parametri fini. Convexitate nu înseamnă automat existența unui minim finit.

O extensie obișnuită este regularizarea L2:

$$
L_{\text{reg}}=L+\frac\lambda2\|W\|_F^2,
\qquad
\nabla_WL_{\text{reg}}=\frac{X^T(P-T)}m+\lambda W.
$$

Ea penalizează ponderile mari și modifică problema de optimizare. **Notebook-ul nu conține acest termen**. Normalizarea intrărilor nu este același lucru cu regularizarea ponderilor.

Selecția unei epoci pe validare poate influența generalizarea, dar nu adaugă un termen de regularizare în formula gradientului.

### 18.4. Ce gradient ar primi intrarea

Dacă ar exista un strat antrenabil anterior, ar fi util și:

$$
\nabla_XL=\frac1m(P-T)W^T.
$$

Dimensiunea rezultatului este $(m\times10)(10\times784)=m\times784$.

Notebook-ul nu are nevoie să calculeze acest gradient, deoarece $X$ este dat și preprocesarea nu se antrenează. Rădăcina pătrată nu este derivată în bucla de învățare.

### 18.5. Costul calculelor

Atât `X @ W`, cât și `X.T @ error` au cost de ordinul:

$$
O(m\cdot784\cdot10)
$$

pentru un batch. Softmax are cost $O(m\cdot10)$, mai mic decât produsele matriciale dominante.

Vectorizarea nu elimină operațiile matematice; le execută în rutine numerice optimizate, fără bucle Python peste fiecare pixel și fiecare clasă. Parametrii ocupă doar $7850\cdot4=31.400$ de octeți în `float32`, fără a include obiectele Python sau datele de antrenare.

## 19. Verificarea explicației și formulările de evitat

Pentru redactarea acestui document au fost inspectate cerința, toate celulele notebook-ului și formele datelor locale. Au fost executate celulele de la încărcarea datelor până la evaluarea modelului, fără rescrierea fișierului de predicții. Rezultatele au reprodus valorile salvate: epoca 83, 5.552/6.000 pe validare și loss 0,279869 la precizia afișată.

Formula gradientului a fost verificată separat pe un exemplu mic, în `float64`, prin diferențe finite centrate:

$$
\frac{\partial L}{\partial\theta_q}
\approx\frac{L(\theta+\varepsilon e_q)-L(\theta-\varepsilon e_q)}{2\varepsilon},
\qquad\varepsilon=10^{-6}.
$$

Abaterea absolută maximă față de gradientul analitic a fost aproximativ $3,25\cdot10^{-10}$ pentru ponderi și $2,86\cdot10^{-10}$ pentru biasuri, într-un caz în care `clip` nu era activ. Actualizarea funcției `update` a coincis cu scăderea gradientului analitic. Aceasta verifică implementarea derivatelor în cazul testat, fără a înlocui demonstrația matematică.

La prezentare, următoarele distincții sunt utile:

| Formulare de evitat | Formulare precisă pentru această soluție |
|---|---|
| „Am o rețea cu straturi ascunse.” | „Am un singur strat antrenabil cu 10 ieșiri.” |
| „Folosesc perceptroni cu prag la antrenare.” | „Folosesc scoruri afine, softmax și cross-entropy.” |
| „`error` este procentul de greșeli.” | „`error` este matricea $P-T$, folosită în gradient.” |
| „După normalizare, fiecare pixel este între 0 și 1.” | „Vectorii nenuli au norma 7; componentele pot depăși 1.” |
| „Gradientul este `Target - prediction`.” | „Gradientul față de scoruri este `prediction - Target`; opusul lui dă direcția de coborâre.” |
| „La fiecare pas scade accuracy error pe validare.” | „Se face un pas pe gradientul loss-ului unui mini-batch de antrenare.” |
| „Se oprește la epoca 83.” | „Se antrenează 120 de epoci și se returnează copia de la epoca 83.” |
| „Am 92,5333% pe test.” | „Am 92,5333% pe cele 6.000 de exemple de validare.” |
| „Softmax face frontierele neliniare în intrarea preprocesată.” | „Softmax păstrează ordinea scorurilor; frontierele sunt hiperplane în caracteristicile preprocesate.” |
| „scikit-learn îmi antrenează modelul.” | „scikit-learn separă datele; forward și gradientul sunt implementate în NumPy.” |

## 20. Formulele de reținut pentru prezentare

Pentru un batch cu $m$ exemple:

$$
\begin{aligned}
Z&=XW+\mathbf1_m b^T,\\
P_{ik}&=\frac{e^{Z_{ik}}}{\sum_l e^{Z_{il}}},\\
L&=-\frac1m\sum_i\log P_{i,y_i},\\
E&=P-T,\\
\nabla_WL&=\frac1mX^TE,\\
\nabla_bL&=\frac1m\sum_iE_{i,:},\\
W&\leftarrow W-\eta\nabla_WL,\\
b&\leftarrow b-\eta\nabla_bL,\\
\hat y_i&=\arg\max_kP_{ik}.
\end{aligned}
$$

O prezentare orală scurtă poate porni astfel:

> Am implementat cu NumPy un clasificator softmax cu 784 de intrări și 10 ieșiri, fără strat ascuns. Separ datele în 54.000 de exemple de antrenare și 6.000 de validare. Aplic rădăcina pătrată intensităților scalate și normalizez fiecare vector nenul la norma 7. Calculez scorurile prin XW + b și probabilitățile prin softmax stabil numeric. Optimizez cross-entropy cu mini-batch gradient descent. Derivata față de scoruri este P minus T, de unde rezultă gradientul ponderilor, X transpus înmulțit cu P minus T, împărțit la numărul de exemple din batch. Rulez 120 de epoci, reduc rata de învățare la fiecare 30 de epoci și păstrez modelul cu accuracy maximă pe validare. În această execuție, modelul ales este cel de la epoca 83, cu 5.552 de răspunsuri corecte din 6.000.

## 21. Întrebări și răspunsuri posibile la profesor

### A. Modelul și datele

**1. Ce ai implementat, mai exact?**

Un clasificator multiclasă cu un singur strat antrenabil: $Z=XW+b$, urmat de softmax. Din punct de vedere statistic, este regresie logistică multinomială. Are 784 de intrări, 10 ieșiri și 7.850 de parametri.

**2. De ce sunt 784 de intrări și 10 ieșiri?**

784 este numărul de componente al fiecărei imagini, egal cu $28\cdot28$. Cele 10 ieșiri corespund celor 10 clase, etichetate de la 0 la 9. Fiecare ieșire are un scor și apoi o probabilitate.

**3. Ce reprezintă o coloană a lui W?**

Ponderile asociate unei clase. Scorul clasei $k$ este produsul scalar dintre intrare și coloana $W_{:,k}$, plus biasul $b_k$.

**4. Care sunt dimensiunile pentru un batch de 64?**

$X$ are forma $(64,784)$, $W$ are $(784,10)$, $b$ are $(10,)$, iar scorurile și probabilitățile au $(64,10)$. Gradientul lui $W$ are tot $(784,10)$, iar cel al biasului are $(10,)$.

**5. De ce avem nevoie de bias?**

Biasul permite deplasarea frontierelor de decizie. Fără el, frontiera dintre două clase, exprimată în caracteristicile de intrare, ar trece prin origine. Pentru $x=0$, predicția probabilistică depinde doar de biasuri.

**6. De ce ai separat validarea de antrenare?**

Pentru a evalua modelul pe exemple care nu au fost folosite în actualizarea gradientului. Setul de validare selectează și epoca returnată, deci nu reprezintă un test complet independent de procesul de selecție.

**7. Ce face `stratify=labels`?**

Păstrează aproximativ proporțiile claselor în antrenare și validare. Nu face clasele egale ca mărime, ci păstrează distribuția lor relativă.

**8. Ce controlează cele două seed-uri?**

`random_state=1` controlează împărțirea datelor. `seed=42` controlează generatorul folosit la inițializarea ponderilor și la permutările din epoci. Reproducerea exactă mai poate depinde de mediul numeric.

### B. Preprocesarea

**9. De ce împarți pixelii la 255?**

Pentru a aduce inițial intensitățile în $[0,1]$, înainte de rădăcina pătrată. În această combinație exactă cu normalizarea L2, factorul 255 se simplifică algebric pentru imagini nenule, dar pașii explică explicit transformarea aplicată.

**10. De ce aplici rădăcina pătrată?**

Ea mărește importanța relativă a intensităților intermediare față de cele maxime. Este o transformare fixă de caracteristici. Eventualul avantaj asupra accuracy este o chestiune experimentală, nu o garanție matematică.

**11. Ce înseamnă normalizarea la norma 7?**

Împart fiecare vector la propria normă euclidiană și îl înmulțesc cu 7. Pentru un vector nenul obișnuit, noua sumă a pătratelor componentelor este $7^2=49$.

**12. De ce ai ales 7? Este o constantă obligatorie?**

Nu. Este o alegere de scară din implementare. Influențează scorurile și mărimea gradientului și trebuie privită împreună cu rata de învățare. Codul nu oferă o demonstrație că 7 ar fi valoarea optimă.

**13. Ce se întâmplă cu o imagine complet neagră?**

Vectorul rămâne zero; `np.maximum(..., 1e-8)` evită împărțirea la zero. Scorurile sunt atunci doar biasurile, iar probabilitățile sunt $\operatorname{softmax}(b)$.

**14. După preprocesare, toate valorile sunt între 0 și 1?**

Nu. Aceasta este adevărat înainte de scalarea finală, dar după normalizarea la 7 pot apărea componente mai mari de 1. Un vector cu o singură componentă nenulă ajunge să aibă componenta respectivă egală cu 7.

**15. Ce informație pierde această normalizare?**

Scara globală a intensității. Două imagini proporționale printr-un factor pozitiv produc aceeași reprezentare, în condițiile în care nu intervin saturare, rotunjire sau pragul de protecție. Structura relativă a intensităților se păstrează.

**16. Este aceasta regularizare L2?**

Nu. Aici folosesc norma L2 pentru a rescala intrările. Regularizarea L2 ar adăuga în loss un termen precum $\lambda\|W\|_F^2/2$, care penalizează ponderile mari. Notebook-ul nu are acest termen.

### C. Softmax și cross-entropy

**17. De ce softmax și nu sigmoid separat pe fiecare ieșire?**

Fiecare exemplu are o singură clasă corectă dintre zece, iar softmax produce o distribuție cu suma 1. Sigmoiduri separate sunt potrivite, de exemplu, când mai multe etichete pot fi simultan adevărate. Cele două variante descriu probleme probabilistice diferite.

**18. De ce scazi maximul înainte de exponențială?**

Pentru a evita overflow-ul. Softmax este invariant la scăderea unei constante comune tuturor scorurilor unei linii, deoarece factorul $e^{-c}$ se simplifică în numărător și numitor.

**19. De ce `axis=1` la softmax?**

Pe fiecare linie sunt cele 10 clase ale aceluiași exemplu. Normalizarea trebuie făcută între clasele acelui exemplu. Folosirea lui `axis=0` ar combina exemple diferite și nu ar reprezenta probabilitățile claselor pentru o singură imagine.

**20. De ce `keepdims=True`?**

Păstrează maximul sau suma fiecărei linii cu forma $(m,1)$. NumPy poate astfel să repete valoarea corectă pe cele 10 coloane ale fiecărei linii prin broadcasting.

**21. Pot să folosesc `argmax` direct pe scoruri?**

Da, la predicție. Softmax păstrează ordinea scorurilor. Pentru gradientul folosit în antrenare sunt necesare probabilitățile, deci acolo `argmax` nu înlocuiește softmax.

**22. Ce este one-hot și unde apare în cod?**

Este un vector cu 1 pe clasa corectă și 0 pe restul. Codul îl folosește implicit: copiază $P$ și scade 1 din probabilitatea clasei corecte pe fiecare linie, obținând $P-T$.

**23. De ce pierderea este doar minus logaritmul probabilității clasei corecte?**

În suma $-\sum_k t_k\log p_k$, toate țintele sunt zero în afară de cea a clasei corecte, care este 1. Rămâne $-\log p_y$.

**24. Ce loss are o predicție uniformă?**

Pentru 10 clase, $p_y=0,1$, deci $-\log(0,1)=\log10\approx2,3026$. Este un reper util pentru o distribuție inițială aproape uniformă.

**25. De ce nu optimizezi direct accuracy?**

Accuracy depinde de o decizie discretă. Este constantă pe regiuni ale spațiului parametrilor și nu oferă un gradient util pentru pași mici. Cross-entropy oferă un semnal continuu legat de probabilitatea clasei corecte.

**26. Accuracy mai mare înseamnă obligatoriu loss mai mic?**

Nu. Accuracy numără clasele corecte, iar loss-ul măsoară și încrederea. Modelul de la epoca 120 are un loss afișat mai mic, dar accuracy mai mică decât modelul selectat de la epoca 83.

**27. Ce face `clip` și există vreo subtilitate matematică?**

Împiedică logaritmul lui zero prin impunerea unui prag minim de $10^{-12}$. Gradientul implementat rămâne cel al cross-entropy standard; în zona în care tăierea este activă, nu coincide cu derivata exactă a loss-ului plafonat raportat.

### D. Gradientul și actualizările

**28. Demonstrează pe scurt de ce gradientul față de scoruri este $p-t$.**

Scriu $\ell=-z_y+\log\sum_ke^{z_k}$. Derivata față de $z_j$ este $-\mathbb1[j=y]+e^{z_j}/\sum_ke^{z_k}=p_j-t_j$. Pentru media unui batch intervine și factorul $1/m$.

**29. De unde apare `X.T @ error`?**

Pentru fiecare pondere, $\partial L/\partial W_{jk}=\frac1m\sum_iX_{ij}E_{ik}$. Această sumă este exact componenta $(j,k)$ a produsului $X^TE/m$.

**30. De ce gradientul biasului este media erorilor?**

Derivata scorului $z_{ik}$ față de $b_k$ este 1. Prin urmare, contribuția fiecărui exemplu este $E_{ik}$, iar derivata pierderii medii este media acestor contribuții.

**31. De ce PDF-ul are plus, iar codul minus?**

PDF-ul folosește diferența țintă minus predicție, iar codul predicție minus țintă. $+\eta(T-P)$ este egal cu $-\eta(P-T)$. Trebuie verificată și convenția pentru forma lui $W$, deoarece ordinea produsului exterior depinde de ea.

**32. De ce împărțim gradientul la numărul de exemple din batch?**

Pentru că optimizăm media pierderilor, nu suma. Astfel, scara gradientului nu este mărită automat de numărul de exemple. La ultimul batch se folosește mărimea reală, 48.

**33. De ce scădem 1 doar din coloana clasei corecte?**

Pentru că doar acolo ținta one-hot este 1. Pe celelalte coloane scădem zero. Rezultatul este exact $P-T$.

**34. De ce actualizarea poate învăța și dintr-un exemplu deja clasificat corect?**

O clasă poate fi maximă fără să aibă probabilitate apropiată de 1. Atât timp cât $p\neq t$, gradientul nu este zero, iar loss-ul încearcă să crească încrederea în clasa corectă.

**35. Folosești backpropagation dacă nu ai straturi ascunse?**

Da. Aplic regula lanțului de la loss la probabilități, apoi la scoruri și parametri. Este cazul simplu al propagării inverse, cu un singur strat antrenabil și gradient calculat explicit.

**36. De ce nu apare derivata softmax separat în cod?**

Pentru că, după compunerea cu cross-entropy, Jacobianul softmax se simplifică în formula $p-t$. Nu este nevoie să construiesc o matrice Jacobian pentru fiecare exemplu.

**37. De ce poți actualiza parametrii fără să calculezi valoarea loss-ului la fiecare batch?**

Pentru că folosesc formula analitică a gradientului. Ea se calculează din intrări, probabilități și etichete. Valoarea scalară a pierderii este utilă pentru monitorizare, dar nu este necesară ca rezultat intermediar în această implementare manuală.

**38. Cum verifici că gradientul este corect?**

Compar formula analitică cu diferențe finite centrate pe o problemă mică în `float64`. Pentru fiecare parametru, estimez derivata prin $[L(\theta+\varepsilon)-L(\theta-\varepsilon)]/(2\varepsilon)$. În verificarea făcută pentru document, eroarea maximă a fost de ordinul $10^{-10}$.

### E. Antrenarea și rezultatele

**39. Care este diferența dintre batch și epocă?**

Un batch produce o actualizare. O epocă parcurge toate exemplele de antrenare. Aici avem 844 de actualizări pe epocă și 120 de epoci.

**40. De ce amesteci exemplele la fiecare epocă?**

Pentru a schimba compoziția batch-urilor și a evita efectele unei ordini fixe, de exemplu gruparea pe clase. Permutarea păstrează fiecare exemplu exact o dată în epocă.

**41. Ce se întâmplă cu ultimul batch?**

Are 48 de exemple, deoarece $54.000=843\cdot64+48$. Codul îl procesează normal, folosind `len(y)` și `.mean()` pentru a calcula media corectă.

**42. De ce reduci learning rate-ul?**

Pentru a permite pași mai mari la început și ajustări mai fine ulterior. În cod rata se înjumătățește la fiecare 30 de epoci: 0,1, 0,05, 0,025 și 0,0125.

**43. Sunt obligatorii ponderi inițiale aleatoare aici?**

Nu. Pentru un singur strat softmax, inițializarea cu zero poate învăța, deoarece țintele produc gradienți diferiți între clase. Inițializarea aleatoare mică este alegerea implementată. Problema simetriei neuronilor ascunși nu se aplică identic acestui model.

**44. De ce folosești `.copy()` când păstrezi cel mai bun model?**

Fiindcă actualizările modifică $W,b$ în loc. Fără copie, „cel mai bun model” ar indica aceleași matrici care continuă să fie modificate, iar valorile epocii selectate s-ar pierde.

**45. De ce este aleasă epoca 83 dacă rulezi 120 de epoci?**

Funcția păstrează epoca cu accuracy maximă pe validare și folosește loss-ul pentru departajarea egalităților. La sfârșit returnează copia selectată, nu automat parametrii ultimei epoci.

**46. Este acesta early stopping?**

Nu în sensul opririi antrenării înainte de termen. Toate cele 120 de epoci sunt executate. Este selecția celui mai bun set de parametri dintre epocile evaluate.

**47. Ce înseamnă concret 92,5333%?**

Modelul a clasificat corect 5.552 dintre cele 6.000 de exemple de validare și a greșit 448. Nu este un scor calculat pe cele 15.000 de exemple de test.

**48. Dacă ai atins 92,5% pe validare, este garantat același scor pe Kaggle?**

Nu. Este alt set de exemple, iar validarea a fost folosită pentru selecție. Pot exista variații statistice sau diferențe între distribuțiile seturilor.

**49. Ai reantrenat pe toate datele etichetate înainte de predicțiile finale?**

Nu. Notebook-ul folosește direct modelul selectat în timpul antrenării pe cele 54.000 de exemple. O reantrenare pe toate datele ar fi un pas suplimentar, care nu apare aici.

### F. Întrebări de aprofundare

**50. Este modelul liniar sau neliniar?**

Scorurile sunt afine în caracteristicile preprocesate și frontierele dintre clase sunt hiperplane în acel spațiu. Softmax produce probabilități neliniare, iar preprocesarea este neliniară în pixelii bruți. Trebuie precizat spațiul și partea modelului la care mă refer.

**51. Softmax schimbă frontiera dintre două clase?**

Nu. Egalitatea $p_a=p_b$ este echivalentă cu $z_a=z_b$. Frontiera este $x^T(W_{:,a}-W_{:,b})+(b_a-b_b)=0$.

**52. Poți avea parametri diferiți cu aceleași predicții probabilistice?**

Da. Dacă adaug același vector tuturor coloanelor lui $W$ și aceeași constantă tuturor biasurilor, toate scorurile unui exemplu se deplasează identic. Softmax rămâne neschimbat.

**53. Este funcția de pierdere convexă?**

Cross-entropy standard a acestui model este convexă în $W,b$, pentru intrări fixate. Log-sum-exp este convexă, scorurile sunt afine în parametri, iar media păstrează convexitatea. Aceasta nu garantează un optim unic sau atingerea lui în 120 de epoci.

**54. Poate loss-ul să tindă spre zero fără ponderi finite optime?**

Da, pe date strict separabile, scalarea parametrilor unui separator poate duce probabilitatea clasei corecte spre 1 și loss-ul spre zero, în timp ce normele parametrilor cresc fără limită. Regularizarea poate schimba acest comportament.

**55. De ce pot exista erori chiar după foarte multe epoci?**

Modelul are o capacitate limitată: învață doar scoruri afine în caracteristicile date. Dacă exemplele nu sunt separabile în această reprezentare, mai multe epoci nu creează automat frontiere mai complexe.

**56. Ar ajuta două straturi liniare consecutive?**

Fără o activare neliniară între ele, compunerea este tot o transformare afină. Nu obțin astfel puterea de reprezentare a unei rețele cu strat ascuns neliniar.

**57. Ce modificare ai putea propune pentru a îmbunătăți soluția?**

În cadrul aceluiași tip de model, aș compara controlat regularizarea L2, rata de învățare și preprocesarea, păstrând un protocol de validare clar. Dacă cerința ar permite schimbarea arhitecturii, un strat ascuns neliniar sau o rețea convoluțională ar extinde familia de funcții reprezentabile. Acestea sunt propuneri, nu componente ale notebook-ului actual.

**58. Ce relație are cross-entropy cu maximum likelihood?**

Produsul probabilităților etichetelor observate este verosimilitatea datelor. Minus logaritmul produsului devine suma termenilor $-\log p_y$. Minimizarea mediei acestor termeni este echivalentă cu maximizarea verosimilității.

**59. Ce se întâmplă dacă adaugi aceeași constantă tuturor biasurilor?**

Toate scorurile unui exemplu cresc cu aceeași constantă, deci softmax și clasa prezisă rămân neschimbate. Contează diferențele dintre biasurile claselor.

**60. Ce dovedește faptul că suma erorilor pe clase este zero?**

Pentru fiecare exemplu, $\sum_k(p_k-t_k)=1-1=0$. Gradientul nu cere o deplasare comună tuturor scorurilor, deoarece o astfel de deplasare nu influențează pierderea softmax. Aceasta este o verificare utilă a formulei și a implementării.
