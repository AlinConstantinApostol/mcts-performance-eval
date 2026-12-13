# Evaluarea performantelor si scalabilitatii algoritmului Monte Carlo Tree Search pe stari din Ultimate Tic-Tac-Toe

**Disciplina:** Evaluarea Performantelor  
**Echipa:** `Apostol Alin-Constantin`, `Diaconu Gabriel`
**Limbaj / Tehnologii:** Python 3.12, `unittest`, `tracemalloc`, `time.perf_counter`, `matplotlib`

---

## a. Enuntarea temei

Tema proiectului consta in **analiza teoretica, demonstratia formala a corectitudinii si evaluarea experimentala a performantelor si scalabilitatii algoritmului Monte Carlo Tree Search (MCTS)** aplicat pe stari ale jocului **Ultimate Tic-Tac-Toe** (tabla $9 \times 9$ alcatuita din 9 mini-table $3 \times 3$, cu regula de directionare pe **aceeasi mini-tabla sau pe o mini-tabla neadiacenta pe 8 directii**, plus mecanism de *fallback* la mutare libera).

Obiectivele principale sunt:
1. Izolarea buclei centrale de cautare MCTS (`MCTS.choose_move`, ~30 de linii de cod) intr-un pachet decuplat de interfata grafica.
2. Stabilirea complexitatii asimptotice (timp si spatiu) in cazul cel mai favorabil (*Best Case*), cel mai defavorabil (*Worst Case*) si mediu (*Average Case*).
3. Demonstrarea formala a corectitudinii partiale si totale a buclei principale (preconditie, postconditie, invarianti de bucla, functii varianta).
4. Verificarea automata a functionarii, invariantilor si scalabilitatii prin teste unitare si profilare empirica (timp, consum de memorie, numar de noduri, adancime si rata de castig) pentru $N \in \{50, 100, 250, 500, 1000, 2000\}$ simulari.

---

## b. Arhitectura generala

Proiectul este organizat modular in trei pachete distincte, separand complet logica de domeniu de infrastructura de testare si profilare:

```text
evaluare_performanta/
├── core/
│   ├── game_engine.py          # Motorul de joc 9x9, validarea regulilor, clonare rapida
│   ├── mcts.py                 # Structura MCTSNode si algoritmul MCTS (blocul analizat)
│   └── scenarios.py            # Generatoare deterministe de stari (Best / Centru T4 / Average / Worst)
├── benchmarks/
│   ├── run_benchmarks.py       # Masurarea timpului, memoriei (tracemalloc), nodurilor si convergentei
│   └── plot_results.py         # Generarea automata a graficelor PNG din CSV-uri
├── tests/
│   ├── test_game_engine.py     # 8 teste unitare pentru regulile jocului si izolarea clonelor
│   ├── test_mcts.py            # 6 teste functionale si verificarea automata a invariantilor
│   └── test_performance.py     # 6 teste automate de scalabilitate, memorie si convergenta
├── results/                    # Date CSV si grafice generate automat la rulare
├── docs/
│   └── documentatie_EP.md      # Documentatia proiectului
├── main.py                     # Punct unic de executie pentru benchmark-uri si grafice
├── requirements.txt            # Dependinte externe (matplotlib)
└── README.md                   # Instructiuni de instalare si rulare
```

Fluxul de executie decupleaza complet simularile de orice strat grafic: `MCTS` interactioneaza cu `GameEngine` printr-o interfata minimala (`clone()`, `get_legal_moves()`, `apply_move(move, validate=False)`, `is_terminal()`, `winner`, `current_player`), iar `benchmarks/` si `tests/` consuma aceleasi scenarii fixe din `core/scenarios.py` pentru a garanta consistenta intre teorie, teste si grafice.

---

## c. Functionalitatea

### 1. Motorul de joc (`core/game_engine.py`)
* Reprezinta tabla $9 \times 9$ printr-un vector liniar `cells` de 81 de intregi (`0=EMPTY`, `1=PLAYER_X`, `2=PLAYER_O`) si starea celor 9 mini-table in `macro_board` (`0=activa`, `1=X`, `2=O`, `3=DRAW`).
* Implementeaza regula de neadiacenta pe 8 directii prin tabelul precalculat `ALLOWED_BOARDS`: dupa o mutare in mini-tabla `last_board`, urmatoarea mutare este permisa in aceeasi mini-tabla sau intr-o mini-tabla care nu ii este vecina (ortogonal sau diagonal). in particular, o mutare in centrul `T4` blocheaza jocul exclusiv in `T4` pana la inchiderea acesteia, caz in care intervine *fallback*-ul la orice mini-tabla activa.
* Ofera clonare rapida `clone()` prin copiere superficiala a celor doua liste (`cells[:]`, `macro_board[:]`), evitand supra-costul functiei `copy.deepcopy()`.

### 2. Algoritmul MCTS – blocul central analizat (`core/mcts.py`)
Algoritmul construieste incremental un arbore asimetric de cautare in $N$ iteratii, fiecare iteratie executand cele patru faze standard (**Selection** cu formula UCB1, **Expansion**, **Simulation / Rollout** aleator si **Backpropagation**). Decizia finala selecteaza copilul cel mai vizitat (*robust child*).

Secventa centrala analizata (~30 de linii de cod):

```python
def choose_move(self, root_state: GameEngine) -> tuple[int, int] | None:
    if root_state.is_terminal():
        self.last_stats = {"time": 0.0, "win_rate": 0.0, "visits": 0, "simulations": self.num_simulations,
                           "nodes_created": 0, "max_depth": 0, "root_visits": 0, "children_visits_sum": 0}
        return None

    start_time = time.perf_counter()
    root = MCTSNode(root_state.clone())

    for _ in range(self.num_simulations):
        node = root

        # Faza 1: Selection (UCB1)
        while node.is_fully_expanded() and node.children:
            node = node.select_child(self.exploration_c)

        # Faza 2: Expansion
        if not node.is_fully_expanded() and not node.state.is_terminal():
            node = node.expand()

        # Faza 3: Simulation (Rollout)
        result = self._simulate(node.state)

        # Faza 4: Backpropagation
        self._backpropagate(node, result)

    best_child = max(root.children, key=lambda ch: ch.visits)
    elapsed = time.perf_counter() - start_time
    nodes_created, max_depth = self._compute_tree_metrics(root)
    # ... salvare metrici in self.last_stats ...
    return best_child.move
```

*Nota:* Colectarea metricilor structurale (`_compute_tree_metrics`) se face **dupa** oprirea cronometrului `elapsed`, astfel incat instrumentarea sa nu influenteze timpii masurati.

### 3. Modulul de scenarii si benchmark (`core/scenarios.py`, `benchmarks/`)
Defineste 5 scenarii deterministe corespunzatoare cazurilor teoretice (`Best (Terminal)`, `Best (Final d=1)`, `Centru T4 (b=5)`, `Average (Mijloc)`, `Worst (Inceput)`), masoara timpul mediu, deviatia standard, memoria maxima alocata (`tracemalloc`), numarul de noduri si adancimea arborelui, si evalueaza rata de castig MCTS contra unui adversar aleator.

---

## d. Rolul fiecarui membru al echipei

| Membru | Modul cod sursa | Contributie teoretica (Cerinta 5) | Teste si documentatie (Cerintele 6–7) |
| :--- | :--- | :--- | :--- |
| **Apostol Alin-Constantin** | Structura proiectului (`requirements.txt`, `README.md`, `.gitignore`), `core/game_engine.py`, `core/scenarios.py`, `benchmarks/run_benchmarks.py`, `benchmarks/plot_results.py`, `main.py`, `results/` | **5a. Analiza complexitatii** (Best / Worst / Average Case pentru timp si spatiu) si corelarea formulelor cu datele experimentale | `tests/test_game_engine.py`, `tests/test_performance.py`; sectiunile **7a, 7b, 7e (complexitate), 7f–7g (scalabilitate si grafice)** |
| **Diaconu Gabriel** | `core/mcts.py` (`MCTSNode`, `MCTS`, UCB1, gestionarea `player_just_moved`, metrice structurale) | **5b. Demonstratia formala a corectitudinii** (preconditie, postconditie, invarianti de bucla $I_1$–$I_3$, functii varianta pentru terminare) | `tests/test_mcts.py` (inclusiv verificarea automata a invariantilor); sectiunile **7c, 7d, 7e (corectitudine), 7f–7g (teste functionale si limitari MCTS)** |

---

## e. Analiza complexitatii si demonstratia corectitudinii (Cerinta 5)

> Conform cerintelor, analiza formala de complexitate si demonstratia de corectitudine sunt realizate pe fragmentul central al algoritmului (`MCTS.choose_move`, ~30 de linii de cod), in timp ce testarea automata, masuratorile experimentale si observatiile suplimentare din sectiunile **f–g** acopera intregul sistem (`GameEngine` + `MCTS`).

### 5a. Analiza complexitatii (timp si spatiu)

#### Notatii
* $N \ge 1$: numarul de simulari (`num_simulations`).
* $M$: numarul total de celule ale tablei ($M = 81$, cu $B = 9$ mini-table).
* $b$: factorul de ramificare ($0 \le b \le M$; pe regula de neadiacenta: $b = 81$ la deschidere, $b \le 54$ dupa colt, $b \le 36$ dupa margine, $b \le 9$ in centrul `T4`).
* $d$: adancimea maxima ramasa pana la o stare terminala ($0 \le d \le 81$).
* $h_i$: adancimea atinsa in faza de Selection la iteratia $i$ ($0 \le h_i \le \min(d, i)$).
* $r_i$: numarul de mutari din simularea aleatorie la iteratia $i$ ($0 \le r_i \le d - h_i$).

#### Costul operatiilor elementare

| Subrutina / Faza | Operatii executate | Complexitate parametrizata | Tabla fixa $9 \times 9$ |
| :--- | :--- | :--- | :--- |
| `is_terminal()` | Comparare `self.winner != EMPTY` | $\Theta(1)$ | $\Theta(1)$ |
| `clone()` | Copiere liste `cells[:]` ($M$) si `macro_board[:]` ($B$) | $\Theta(M)$ | $\Theta(1)$ |
| `apply_move(..., validate=False)` | Scriere celula + verificare 8 linii castigatoare local/global | $\Theta(1)$ | $\Theta(1)$ |
| `get_legal_moves()` | Parcurgere mini-table permise $\times$ 9 celule | $O(M)$ | $\Theta(1)$ |
| **1. Selection** | Coborare $h_i$ niveluri, evaluand UCB1 pe cel mult $b$ copii/nivel | $O(h_i \cdot b)$ | $O(h_i)$ |
| **2. Expansion** | `pop(idx)` ($O(b)$) + `clone()` + `apply_move()` + `get_legal_moves()` | $O(b + M) = O(M)$ | $\Theta(1)$ |
| **3. Simulation** | `clone()` + bucla de $r_i$ mutari cu `get_legal_moves()` si `apply_move()` | $\Theta((r_i + 1) \cdot M)$ | $\Theta(r_i + 1)$ |
| **4. Backpropagation** | Parcurgere ascendenta prin pointerul `parent` ($h_i + 1$ noduri) | $\Theta(h_i + 1)$ | $\Theta(h_i + 1)$ |
| **Selectia finala** | `max(root.children)` peste $\min(N, b_0)$ copii | $O(\min(N, b_0))$ | $O(1)$ |

#### Complexitatea in timp

Costul total al metodei `choose_move` este:

$$T(N) = \Theta(M) + \sum_{i=1}^{N} \Big( T_{\text{sel}}(i) + T_{\text{exp}}(i) + T_{\text{sim}}(i) + T_{\text{back}}(i) \Big) + O(\min(N, b_0))$$

1. **Cazul cel mai favorabil (*Best Case*):**
   * *Stare deja terminala:* `root_state.is_terminal()` este `True`, metoda returneaza `None` imediat, fara alocarea arborelui si fara intrarea in bucla:
     $$T_{\text{best}}^{\text{terminal}}(N) = \Theta(1)$$
   * *Stare activa de final ($d = 1, b_0 = 1$):* o singura mutare legala inchide jocul. La $i = 1$ se expandeaza unicul copil (terminal, $r_1 = 0$); la $i = 2 \dots N$ Selection coboara un pas ($h_i = 1$), Expansion este sarita, Simulation face doar `clone()` ($r_i = 0$) si Backpropagation urca 1 pas:
     $$T_{\text{best}}^{\text{activ}}(N, M) = \Theta(N \cdot M) \;\xrightarrow{M=81}\; \Theta(N)$$

2. **Cazul cel mai defavorabil (*Worst Case*):**
   Apare pe tabla goala ($d = M = 81, b_{\max} = 81$), unde simularile dureaza $r_i = \Theta(d)$ pasi si fiecare iteratie expandeaza un nod nou ($h_i \le \min(d, N)$):
   $$T_{\text{worst}}(N, b, d, M) = O\Big(N \cdot \big(\min(d, N) \cdot b + d \cdot M\big)\Big) = O(N \cdot d \cdot M)$$
   Pe tabla fixa $9 \times 9$, $d \cdot M \le 6561$ este constant, deci asimptotic in raport cu $N$:
   $$T_{\text{worst}}(N) = O(N)$$

3. **Cazul mediu (*Average Case*):**
   Notand cu $\bar{b}$ factorul mediu de ramificare, $\bar{d}$ adancimea medie ramasa si $\bar{h}(N) \approx \min(\bar{d}, \log_{\bar{b}} N)$ adancimea medie explorata de UCB1, lungimea medie a simularii este $\bar{r} = \bar{d} - \bar{h}(N)$:
   $$T_{\text{avg}}(N) = \Theta\!\left(N \cdot \Big(\bar{b} \cdot \min(\bar{d}, \log_{\bar{b}} N) + (\bar{d} - \bar{h}(N) + 1) \cdot M\Big)\right)$$
   Pentru valori uzuale ale lui $N$, termenul de simulare $(\bar{d} - \bar{h}(N) + 1) \cdot M$ domina costul de selectie, producand o scalare aproape liniara in $N$, dar cu o panta care scade accentuat pe masura ce jocul avanseaza ($\bar{d}$ scade).

#### Complexitatea in spatiu

Utilizarea `__slots__` in `MCTSNode` pastreaza memoria per nod la $\Theta(M)$. Fiecare iteratie creeaza cel mult 1 nod nou, deci numarul de noduri alocate este $|V_N| \le \min(N + 1, S_{\text{sub}})$, unde $S_{\text{sub}}$ este dimensiunea subarborelui accesibil:

| Caz | Noduri create ($|V_N|$) | Spatiu parametrizat | Tabla fixa $9 \times 9$ |
| :--- | :--- | :--- | :--- |
| **Best Case (terminal)** | $0$ | $\Theta(1)$ | $\Theta(1)$ |
| **Best Case (activ, $d = 1, b_0 = 1$)** | $2$ | $\Theta(M)$ | $\Theta(1)$ |
| **Average Case** (mijloc de partida) | $\Theta(N)$ (sub $N + 1$) | $\Theta(N \cdot M)$ | $\Theta(N)$ |
| **Worst Case** (deschidere, $S_{\text{sub}} \gg N$) | $N + 1$ | $\Theta(N \cdot M)$ | $\Theta(N)$ |

---

### 5b. Demonstratia formala a corectitudinii (`MCTS.choose_move`)

#### Preconditie ($P$) si Postconditie ($Q$)
* **$P$:** `root_state` este o instanta valida de `GameEngine` (daca `root_state.winner == EMPTY`, atunci multimea mutarilor legale $L(\text{root\_state}) \neq \emptyset$); $N = \text{self.num\_simulations} \in \mathbb{N}^*$; $c = \text{self.exploration\_c} \ge 0$.
* **$Q$:** `root_state` ramane nemodificata. Daca `root_state.is_terminal()` este `True`, se returneaza `None`. Altfel, algoritmul se termina in timp finit si returneaza o mutare legala $m^* \in L(\text{root\_state})$ care maximizeaza numarul de vizite intre copiii directi ai radacinii, cu `root.visits == N` si $\sum_{ch \in \text{root.children}} ch.\text{visits} = N$.

#### Corectitudinea partiala (metoda invariantului de bucla)
Pentru ramura terminala, `if root_state.is_terminal():` returneaza imediat `None` fara a altera intrarea, satisfacand direct $Q$.

Pentru ramura non-terminala, inainte de bucla se creeaza `root = MCTSNode(root_state.clone())`, izoland starea originala. Definim **invariantul de bucla $I(k)$**, verificat dupa iteratia $k$ ($0 \le k \le N$):
* **$I_1$ (Validitate structurala):** Arborele cu radacina `root` este valid si are $1 \le |V_k| \le k + 1$ noduri; pentru orice nod $u \neq \text{root}$, $u.\text{move} \in L(u.\text{parent.state})$ si `u.player_just_moved` este jucatorul la mutare din `u.parent.state`.
* **$I_2$ (Conservarea vizitelor si scorurilor):** `root.visits == k` si $\sum_{ch \in \text{root.children}} ch.\text{visits} = k$; pentru orice nod $u \neq \text{root}$, $u.\text{visits} \ge 1$ si $0 \le u.\text{wins} \le u.\text{visits}$.
* **$I_3$ (Existenta candidatilor):** Daca $k \ge 1$, atunci `len(root.children) >= 1` si $\forall ch \in \text{root.children},\; ch.\text{move} \in L(\text{root\_state})$.

Verificarea etapelor:
1. **Initializare ($k = 0$):** $|V_0| = 1 \le 1$, `root.visits == 0`, `root.children == []` (suma $0$), cuantificatorii pentru $u \neq \text{root}$ sunt vacuus adevarati, iar premisa $k \ge 1$ din $I_3$ nu este activa. Deci $I(0)$ este adevarat.
2. **Mentinere ($I(k) \implies I(k + 1)$):**
   * *Selection:* Pentru orice nod intern complet expandat, $ch.\text{visits} \ge 1$ si $u.\text{visits} \ge 1$ (din $I_2$), deci formula UCB1 $\frac{ch.\text{wins}}{ch.\text{visits}} + c\sqrt{\frac{\ln(u.\text{visits})}{ch.\text{visits}}}$ este bine definita (fara impartire la $0$ si fara radical negativ).
   * *Expansion:* Daca `root` nu era complet expandat, se apeleaza `root.expand()`, adaugand un copil direct $c$ obtinut printr-o mutare legala si crescand $|V|$ cu $1$. Altfel, Selection coboara obligatoriu prin exact un copil direct $c \in \text{root.children}$, iar `expand()` creeaza cel mult 1 nod nou in subarborele lui $c$. in ambele cazuri $|V_{k+1}| \le k + 2$.
   * *Simulation:* `_simulate` ruleaza pe o clona separata, returnand $r \in \{\text{PLAYER\_X}, \text{PLAYER\_O}, \text{DRAW}\}$ fara a modifica arborele.
   * *Backpropagation:* `_backpropagate` parcurge drumul unic de la nodul selectat/expandat pana la `root`, incrementand `visits` cu $+1$ si `wins` cu $\delta \in \{0, 0.5, 1\}$ pe fiecare nod al drumului. Exact un singur copil direct $c$ al radacinii si nodul `root` isi incrementeaza vizitele cu $+1$, deci `root.visits == k + 1`, $\sum ch.\text{visits} = k + 1$, iar $0 \le u.\text{wins} \le u.\text{visits}$ si $u.\text{visits} \ge 1$ se pastreaza. Astfel $I(k + 1)$ este adevarat.
3. **Terminare ($k = N$):** Din $I(N)$ si $N \ge 1$, rezulta `len(root.children) >= 1` (deci `max(root.children, ...)` nu esueaza si returneaza o mutare legala $m^*$), `best_child.visits >= 1` (nu exista impartire la $0$ la calculul `win_rate`), `root.visits == N` si $\sum ch.\text{visits} = N$. Postconditia $Q$ este demonstrata.

#### Corectitudinea semantica a lui `_backpropagate`
in `expand()`, atributul `player_just_moved` este capturat **inainte** ca `apply_move()` sa comute tura catre adversar. Deoarece UCB1 la nivelul parintelui evalueaza mutarile efectuate de jucatorul aflat la rand in parinte, recompensarea nodului copil cu `+1.0` cand `result == node.player_just_moved` (si `+0.5` la `DRAW`) asigura maximizarea sansei de castig a jucatorului activ, nu a adversarului.

#### Demonstratia terminarii (Corectitudine totala)
Fiecare dintre cele 4 bucle ale algoritmului admite o functie varianta $v \in \mathbb{N}$ strict descrescatoare si marginita inferior de $0$:

| Bucla | Functie varianta $v \in \mathbb{N}$ | Justificare |
| :--- | :--- | :--- |
| `for _ in range(N)` (`choose_move`) | $v_1(k) = N - k$ | Scade cu $1$ la fiecare iteratie; se opreste exact dupa $N$ pasi. |
| `while node.is_fully_expanded() and node.children` (Selection) | $v_2(\text{node}) = \text{celule libere in } \text{node.state}$ | Fiecare copil ocupa $+1$ celula fata de parinte; cel mult $81$ pasi. |
| `while not sim_state.is_terminal()` (Simulation) | $v_3(\text{sim\_state}) = \text{celule libere in } \text{sim\_state}$ | Fiecare mutare ocupa o celula goala; la $0$ celule libere toate mini-tablele sunt inchise si `winner != EMPTY` ($\le 81$ pasi). |
| `while node is not None` (Backpropagation) | $v_4(\text{node}) = \text{adancimea lui } \text{node}$ | Arborele este aciclic; `node = node.parent` scade adancimea cu $1$ pana la `None` ($\le 81$ pasi). |

intrucat corectitudinea partiala si terminarea sunt demonstrate, algoritmul este **total corect**.

---

## f. Explicatia testelor automate si a rezultatelor experimentale (Cerinta 6)

### 1. Suita de teste automate (`unittest`)
Executata prin `python -m unittest discover -s tests -v`, suita cuprinde **20 de teste automate**, toate trecute cu succes (**20/20 OK in 2,507 s**):

* **`tests/test_game_engine.py` (8 teste):** verifica starea initiala (81 mutari legale), bijectia conversiilor de coordonate `coords_to_move`/`move_to_coords`, restrictia de neadiacenta pe colt (`T0`), blocarea in centrul `T4` urmata de *fallback*, detectarea victoriei globale, detectarea remizei pe mini-tabla, izolarea clonelor si rularea completa a 50 de partide aleatorii fara blocaje.
* **`tests/test_mcts.py` (6 teste):** verifica validitatea mutarilor returnate, detectarea mutarii castigatoare imediate in `Centru T4` (`(4, 2)`), cazul fortat `d=1` (exact 2 noduri create), comportamentul pe stare terminala (`None`, 0 noduri), respingerea valorilor invalide $N \le 0$ (`ValueError`) si **verificarea automata a invariantilor $I_1$–$I_3$** si a nemodificarii starii de intrare pentru $N \in \{1, 25, 120\}$ pe toate scenariile active.
* **`tests/test_performance.py` (6 teste):** verifica automat ca starea terminala ruleaza in timp constant ($< 5\text{ ms}$ la $N = 2000$), ca spatiul pentru `Best (Final d=1)` ramane constant (2 noduri atat la $N=50$, cat si la $N=500$), ca `Worst Case` este de peste $3\times$ mai lent decat `Best Case`, ca trecerea $N: 100 \to 400$ respecta tendinta liniara, ca memoria peak pentru $N = 300$ respecta marginea $|V_N| \le N + 1$ si plafonul $< 5\text{ MiB}$, si ca `MCTS(80)` invinge consistent un jucator aleator ($\ge 5/6$ partide).

### 2. Rezultatele benchmark-ului de scalabilitate (`results/scalability_data.csv`)
Fiecare configuratie a fost rulata pe 5 incercari independente (`seed` controlat, `gc.collect()` inainte de `tracemalloc.start()`). Mediile obtinute:

| Scenariu | $b_0$ | $N = 50$ | $N = 100$ | $N = 250$ | $N = 500$ | $N = 1000$ | $N = 2000$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Best (Terminal)** – timp / mem / noduri | 0 | 0,00 ms / 0,3 KiB / 0 | 0,00 ms / 0,3 KiB / 0 | 0,00 ms / 0,3 KiB / 0 | 0,00 ms / 0,3 KiB / 0 | 0,00 ms / 0,3 KiB / 0 | 0,00 ms / 0,3 KiB / 0 |
| **Best (Final $d=1$)** – timp / mem / noduri | 1 | 0,36 ms / 3,9 KiB / 2 | 0,64 ms / 3,8 KiB / 2 | 1,42 ms / 3,8 KiB / 2 | 3,15 ms / 3,9 KiB / 2 | 6,62 ms / 3,9 KiB / 2 | 13,63 ms / 3,9 KiB / 2 |
| **Centru T4 ($b=5$)** – timp / mem / noduri | 5 | 4,71 ms / 41,2 KiB / 26,2 | 6,84 ms / 52,8 KiB / 35,0 | 11,60 ms / 71,3 KiB / 48,0 | 17,69 ms / 87,3 KiB / 58,0 | 24,31 ms / 101,5 KiB / 67,2 | 36,77 ms / 115,3 KiB / 74,4 |
| **Average (Mijloc)** – timp / mem / noduri | $\ge 10$ | 7,46 ms / 98,0 KiB / 47,0 | 14,71 ms / 185,3 KiB / 90,8 | 36,00 ms / 437,6 KiB / 218,2 | 69,13 ms / 838,0 KiB / 427,0 | 136,04 ms / 1590,2 KiB / 826,8 | 296,11 ms / 3000,6 KiB / 1574,8 |
| **Worst (inceput)** – timp / mem / noduri | 81 | 62,05 ms / 204,2 KiB / 51 | 119,18 ms / 391,6 KiB / 101 | 307,94 ms / 955,4 KiB / 251 | 612,98 ms / 1892,4 KiB / 501 | 1243,27 ms / 3756,0 KiB / 1001 | 2472,22 ms / 7457,4 KiB / 2001 |

![Scalabilitatea timpului de executie](../results/time_vs_simulations.png)
![Consum de memorie si noduri create](../results/memory_and_nodes_vs_simulations.png)

#### Interpretarea rezultatelor de scalabilitate
1. **Confirmarea liniaritatii $O(N)$ si a dependentei de faza jocului:** Pe `Worst (inceput)`, costul per simulare ramane practic constant in jurul valorii de **1,23 ms/simulare** (de la $N=50$ la $N=2000$ factorul de scalare este $40\times$, iar timpul creste de **$39{,}84\times$**). Pe `Average (Mijloc)`, panta scade la **~0,14 ms/simulare** (de ~8,5$\times$ mai rapid decat la inceput, datorita lungimii reduse a rollout-urilor), iar pe `Best (Final d=1)` scade la **~0,0068 ms/simulare** — la $N=2000$, cazul cel mai defavorabil este de **$181\times$ mai lent** decat cel mai favorabil activ.
2. **Comportamentul sub-liniar pe `Centru T4 (b=5)`:** Timpul per simulare scade de la **0,094 ms/sim** ($N=50$) la **0,018 ms/sim** ($N=2000$), iar numarul de noduri se plafoneaza treptat spre ~74. Explicatia este strans legata de UCB1: mutarea castigatoare `(4, 2)` duce direct intr-o stare terminala ($r = 0$ pasi in rollout). Pe masura ce $N$ creste, UCB1 concentreaza o proportie tot mai mare de simulari pe aceasta ramura terminala cu cost minim, reducand costul marginal al fiecarei iteratii suplimentare.
3. **Validarea complexitatii in spatiu:** Pe `Worst (inceput)`, numarul de noduri este exact **$N + 1$** la toate nivelurile, iar consumul de memorie scaleaza strict liniar (**~3,73 KiB/nod**, ajungand la 7,28 MiB la $N=2000$). Pe `Average (Mijloc)`, amprenta per nod este mai mica (**~1,91 KiB/nod**) deoarece listele `untried_moves` ale nodurilor contin mai putine tupluri decat la inceputul jocului, iar numarul de noduri ramane sub $N + 1$ pe masura ce arborele atinge stari terminale. Pe `Best (Final d=1)`, memoria ramane strict constanta la **3,9 KiB** (2 noduri), confirmand spatiul $\Theta(1)$.

### 3. Rezultatele benchmark-ului de convergenta (`results/convergence_data.csv`)
Evaluarea calitatii deciziei MCTS contra unui jucator aleator pe 12 partide per nivel (alternand cine incepe pentru a elimina avantajul primei mutari):

| Simulari ($N$) | Victorii / Remize / infrangeri | Rata de castig (%) | Timp mediu / mutare (ms) |
| :---: | :---: | :---: | :---: |
| **10** | 6 / 1 / 5 | 50,0 % | 1,29 ms |
| **50** | 12 / 0 / 0 | 100,0 % | 6,87 ms |
| **150** | 12 / 0 / 0 | 100,0 % | 21,08 ms |
| **300** | 12 / 0 / 0 | 100,0 % | 45,16 ms |

![Compromisul calitate vs timp](../results/quality_vs_time.png)

La $N = 10$, algoritmul nu reuseste nici macar sa expandeze toti copiii radacinii in fazele cu factor de ramificare mare ($b \in [36, 81]$), motiv pentru care performanta se situeaza la doar 50%. incepand cu $N = 50$ (~6,87 ms/mutare), rata de castig contra unui adversar aleator ajunge la 100%, demonstrand eficienta practica a algoritmului chiar si la bugete de timp sub 10 ms/mutare.

---

## g. Explicatii suplimentare legate de corectitudine, complexitate si optimizari

1. **Principalul gat de sticla (*bottleneck*) si optimizari posibile:**
   * **Costul rollout-ului (`_simulate`):** apelarea repetata a `get_legal_moves()` la fiecare pas al simularii aleatorii consuma cea mai mare parte a timpului de executie pe deschidere. O optimizare directa este generarea unei singure mutari aleatorii direct din mini-tablele permise fara alocarea intregii liste de mutari legale sau utilizarea de *bitboards* (intregi pe 9 biti per mini-tabla).
   * **Extragerea din `untried_moves`:** `untried_moves.pop(idx)` in `expand()` are complexitate $O(b)$ din cauza deplasarii elementelor in lista; prin tehnica *swap-with-last-and-pop* (`moves[idx], moves[-1] = moves[-1], moves[idx]; move = moves.pop()`), operatia devine strict $O(1)$.
   * **Reducerea amprentei de memorie:** stocarea starii complete `GameEngine` in fiecare nod costa ~1,9–3,7 KiB/nod. in variante avansate de MCTS se poate stoca doar mutarea `move` in nod si se poate reconstrui starea prin aplicarea/anularea mutarilor (*make/unmake*) in timpul parcurgerii, reducand spatiul la cateva zeci de octeti per nod.

2. **Limitarea teoretica a MCTS pur („orbirea la mat intr-o mutare”):**
   * MCTS standard acorda aceeasi recompensa (`+1.0`) atat unei victorii obtinute intr-o singura mutare, cat si uneia obtinute dupa 15 mutari. Daca factorul de ramificare este mare fata de $N$ si pozitia este deja foarte avantajoasa, mai multe mutari pot inregistra o rata de castig de 100% in rollouts, caz in care UCB1 distribuie vizitele aproape uniform.
   * Acest fenomen a fost observat experimental in dezvoltarea testelor unitare si poate fi eliminat in aplicatii reale printr-o verificare preliminara de adancime 1 (*1-ply win check*) sau prin penalizarea usoara a adancimii in recompensa de backpropagation.

3. **Mediu de executie si reproductibilitate:**
   * Toate masuratorile au fost realizate in Python 3.12 (`.venv` izolat), folosind `time.perf_counter()` (rezolutie de sub-microsecunda) si `tracemalloc`, cu seminte fixe (`random.seed`) si colectare de memorie explicita (`gc.collect()`) intre incercari pentru a asigura reproductibilitatea rezultatelor.