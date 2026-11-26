# Meta-neuron — zwięzła teoria architektury

Ten dokument opisuje formalny rdzeń modelu **Meta-neuronu** zaimplementowanego w pakiecie `metaneuron` (pamięć pojęć + serwer MCP) oraz kierunek rozwoju w stronę dynamicznej sieci pojęć.

---

## 1. Idea główna

**Meta-neuron** to mały, skończony „świat relacji” reprezentujący pojedyncze pojęcie lub stan kontekstowy. Zamiast płaskiego wektora w przestrzeni wysokowymiarowej (embeddingu), każde pojęcie jest opisane jako aktywny podgraf w przestrzeni cech 3D z jawnym kosztem złożoności i bramkowaną komunikacją.

Architektura opiera się na trzech warstwach:
1. **Geometria (struktura):** pozycje cech w powłoce 3D, podział na bloki tematyczne i wagi relacji par.
2. **Stany (treść):** aktywność cech (`[0, 1]` z progiem tkanki żywej `>= 0.5`).
3. **Bramy (autorytet):** deterministyczna weryfikacja bliskości centroidów, budżetu złożoności, minimalnego pokrycia i żywego portu.

---

## 2. Definicja formalna i aksjomaty

Meta-neuron osadzony w przestrzeni cech to piątka:

$$\mathcal{M} = (P,\; x,\; E,\; \mathcal{B},\; \sigma)$$

gdzie:
* $P = \{p_0, p_1, \dots, p_{M-1}\} \subset \mathbb{R}^3$, przy czym $p_0 = (0,0,0)$ to **zarezerwowane centrum** (punkt odniesienia), a każda cecha $p_i$ ($i \ge 1$) leży w powłoce $r_{\min} \le \|p_i\| \le r_{\max}$ z separacją $\|p_i - p_j\| \ge \varepsilon$.
* $x \in [0, 1]^{M-1}$ to wektor wag cech (cechy o wadze $\ge 0.5$ tworzą aktywną tkankę świata).
* $\mathcal{B}$ to rozłączna partycja cech na $k$ bloków.
* $E$ to skompresowany graf relacji w przestrzeni blokowej, z wagami Gaussa $w_{ij} = \exp(-\alpha \|p_i - p_j\|^2)$.
* $\sigma$ to eksportowana **sygnatura świata** (centroid, aktywność, profil bloków, budżet globalny $Z_W$ i lokalny $Z_{\text{local}}$).

### Zasady konstrukcyjne
* **Skończoność pojedynczego świata (`world_n_max = 24`):** słownik całej bazy może rosnąć (`n_max`), ale pojedynczy meta-neuron (aktywny `World`) jest ograniczony do co najwyżej 23 aktywnych cech + centrum (`N <= 24`). Liczba `24` jest świadomą decyzją inżynierską (czytelność sygnatury i niski koszt relacji), a nie własnością fizyczną.
* **Relacje par i kompresja blokowa:** w modelu płaskim liczba par dla $N$ punktów wynosi dokładnie $\binom{N}{2} = \frac{N(N-1)}{2} = T_{N-1}$ (np. $\binom{24}{2} = 276$). Podział na bloki utrzymuje pełne połączenia wewnątrz bloków i pojedyncze najkrótsze mosty między bliskimi blokami ($d_{\text{centroid}} \le r_{\text{inter}}$), co redukuje liczbę krawędzi z $R_{\text{flat}}$ do $R_{\text{block}}$ ($\chi = R_{\text{block}} / R_{\text{flat}} < 1$).
* **Geometria ze współwystępowania:** kierunki bloków rozkładane są deterministycznie na sferze (spirala Fibonacciego), a następnie pozycje cech w powłoce są dociągane siłowo na podstawie ich współwystępowania w pojęciach (`placement="cooccurrence"`). Dzięki temu często współwystępujące cechy zbliżają się do siebie nawet na granicach różnych bloków.

---

## 3. Budżet złożoności

Dla każdego świata wyliczany jest koszt strukturalny oraz budżet aktywny:

$$C_T = N + R_{\text{block}} + \beta A_{\text{active}} + \gamma V_{\text{weak}}$$

gdzie $A_{\text{active}}$ to suma wag aktywnych krawędzi, a $V_{\text{weak}}$ to liczba słabych krawędzi ($w < w_{\text{weak}}$). Z tego wynikają metryki:
* **Budżet przestrzeni:** $Z_W = \frac{C_T}{\text{capacity}}$ (znormalizowany koszt przestrzeni z aktywnością).
* **Budżet lokalny świata:** $Z_{\text{local}} = \frac{n_{\text{active}} + \beta A_{\text{active}}}{\text{world\_n\_max}}$ — różnicuje konkretne pojęcia w obrębie jednej bazy i blokuje nadmiernie rozlane reprezentacje.
* **Wskaźniki pomocnicze:** kompresja $\chi = R_{\text{block}}/R_{\text{flat}}$, koszt na punkt $\rho = C_T/N$.

---

## 4. Sygnatura, porty i brama meta-krawędzi

Dwa światy $A$ i $B$ (np. zapytanie i pojęcie, albo dwa pojęcia w konstelacji) mogą połączyć się **meta-krawędzią**, jeśli przejdą wszystkie warunki bramy:

1. **Bliskość centroidów:** $\|c_A - c_B\| \le \text{gate\_radius}$ (centroid liczony jest ważenie po aktywnych/niezerowych cechach).
2. **Budżet:** $Z_{W,A} + Z_{W,B} \le \text{budget\_cap}$ oraz $Z_{\text{local},A} + Z_{\text{local},B} \le \text{local\_budget\_cap}$.
3. **Żywy port (bez fallbacku):** istnieje para aktywnych cech $(f_a \in A,\; f_b \in B)$ leżąca na „tkance żywej” (stopień strukturalny obu cech $\ge \theta$) w odległości $d(f_a, f_b) \le \text{port\_radius}$. Jeśli żadna cecha nie osiąga $\theta$, port ma status `dead_tissue` i brama odrzuca połączenie.
4. **Próg nakładania (opcjonalny):** przy $\text{min\_dice} > 0$ wymagane jest minimalne ważone nakładanie cech $\text{weighted\_dice}(A, B) \ge \text{min\_dice}$, co chroni przed przypadkowymi kolizjami centroidów dla zapytań szumowych.

### Dopasowanie i wyjaśnialność
Ranking zapytań łączy cztery interpretowalne składowe sumujące się do `1.0`:

$$\text{score} = w_{\text{dice}}\cdot\text{weighted\_dice} + w_{\text{geom}}\cdot\text{geom} + w_{\text{struct}}\cdot\text{struct} + w_{\text{activity}}\cdot\text{activity}$$

Każde trafienie zwraca dokładnie: co pasuje (`matched`), czego brakuje (`missing`), jakie dodatkowe cechy sugeruje pojęcie (`extra`) oraz powody decyzji bramy (`PASS`/`FAIL`). Na bazie `extra` funkcja `suggest_next_feature()` wybiera kolejną cechę maksymalizującą zysk informacyjny między czołowymi kandydatami.

---

## 5. Co działa dziś, a co jest kierunkiem badawczym

* **Zrealizowane i przetestowane (`v0.1` + MCP):**
  * deterministyczna przestrzeń cech z geometrią współwystępowania i kompresją blokową,
  * lokalny budżet świata, miękkie wagi zapytań, bramy z żywymi portami bez fallbacku,
  * pamięć pojęć (`ConceptMemory`), aktywne podpowiadanie kolejnych pytań, ewaluacja z baseline'ami (`dice_only`, `idf_cosine`) oraz bez-zależnościowy serwer MCP (`stdio`).
* **Kierunek dalszego rozwoju (sieć dynamiczna):**
  * **Propagacja w konstelacji:** wielokrokowe wzmacnianie spójnych par pojęć przez porty i wyciszanie sprzecznych hipotez kanałem hamującym (E/I).
  * **Lokalna plastyczność:** adaptacja wag lub dodawanie nowych meta-neuronów bez przebudowy całej bazy (pamięć ciągła bez katastrofalnego zapominania).
