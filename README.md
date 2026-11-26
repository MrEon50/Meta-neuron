# Meta-neuron — teoria, audyt i implementacja (`Concept Memory` + MCP)

Ten katalog zawiera dopracowaną teorię **Meta-neuronu**, audyt materiałów źródłowych oraz lekki, deterministyczny projekt w Pythonie: **`metaneuron` — interpretowalną pamięć pojęć (`Concept Memory`) z serwerem MCP dla agentów AI**.

Projekt jest świadomie oszczędny i modularny: zero zależności runtime (tylko biblioteka standardowa Pythona 3.10+), brak GPU i brak uczenia sieci.

## Co jest w katalogu

| Plik / katalog | Zawartość |
|---|---|
| **`metaneuron/`** | pakiet Pythona: `model.py`, `metrics.py`, `memory.py`, `evaluate.py`, `mcp_server.py`, `cli.py` |
| **`examples/diagnostics.json`** | przykładowa baza diagnostyczna (22 cechy, 10 pojęć, 4 zapytania) |
| **`examples/topics.json`** | baza tematów technicznych (22 cechy, 10 pojęć, 9 zapytań) |
| **`examples/benchmark_incidents.json`** | większa baza benchmarkowa (30 cech, 14 pojęć, 9 zapytań + 2 szumowe) |
| **`tests/test_metaneuron.py`** | testy jednostkowe `unittest` (17 testów: geometria, budżet, bramy, MCP, ewaluacja) |
| **`Meta-neuron.md`** | zwięzła teoria architektury: definicja, budżet, bramy, porty i kierunek sieciowy |

## Szybki start (CLI)

Wymagania: Python 3.10+, brak zewnętrznych zależności.

```powershell
python -m metaneuron demo
python -m metaneuron list
python -m metaneuron query --features paper_jam roller_noise wrinkled_paper
python -m metaneuron suggest --features faded_print streaks
python -m metaneuron explain paper_feed
python -m metaneuron compare --baselines --details
python -m metaneuron selftest
python -m unittest discover -s tests -v
```

Opcjonalna instalacja w trybie edytowalnym:

```powershell
python -m pip install -e .
metaneuron demo
```

## Użycie jako serwer MCP dla agentów AI

`metaneuron` udostępnia wbudowany serwer **Model Context Protocol (JSON-RPC 2.0 przez `stdio`)** bez żadnych zewnętrznych paczek:

```powershell
# Tryb tylko do odczytu (domyślny, bezpieczny)
python -m metaneuron mcp --kb examples/diagnostics.json

# Tryb z możliwością zapisu nowych pojęć na dysk (gdy agent wywoła save=true)
python -m metaneuron mcp --kb examples/diagnostics.json --writable
```

### Konfiguracja w kliencie MCP (Antigravity / Claude Desktop / Cursor / VS Code)

```json
{
  "mcpServers": {
    "metaneuron": {
      "command": "python",
      "args": [
        "-m",
        "metaneuron",
        "mcp",
        "--kb",
        "C:/sciezka/do/metaneuron/examples/benchmark_incidents.json"
      ]
    }
  }
}
```

### Narzędzia i zasoby wystawiane przez serwer MCP

| Narzędzie MCP | Do czego służy | Kluczowe argumenty |
|---|---|---|
| `memory_list` | Pobiera słownik cech (z blokami) i listę pojęć w bazie | — |
| `memory_query` | Zwraca ranking pojęć, decyzje bram (`PASS`/`FAIL`), `matched`/`missing`/`extra`, spójność konstelacji oraz propozycje kolejnych pytań | `features` (lista lub `{cecha: waga}`), `rejected`, `top_k`, `allow_bridge` |
| `memory_suggest_next` | Wskazuje cechy najlepiej rozdzielające głównych kandydatów (`info_gain`) | `features`, `rejected`, `limit` |
| `memory_explain` | Szczegółowa inspekcja pojęcia: profil bloków, budżet (`Z_W`, `Z_local`), porty i sąsiedzi | `name`, `neighbors` |
| `memory_check_constellation` | Sprawdza bramy i spójność między wskazaną grupą pojęć (weryfikacja zgodności hipotez) | `names` |
| `memory_add_concept` | Dodaje nowe pojęcie w pamięci (zapis na dysk wymaga `--writable` i `save: true`) | `name`, `features`, `description`, `save` |

Dodatkowo serwer wystawia zasób `metaneuron://kb/summary` (`resources/list`, `resources/read`).

## API w Pythonie

```python
from metaneuron import ConceptMemory

memory = ConceptMemory.load("examples/diagnostics.json")

# Obsługuje także miękkie wagi cech [0, 1] oraz cechy wykluczone (rejected)
result = memory.query({"faded_print": 1.0, "streaks": 0.8}, rejected=["overheat"])
for hit in result.hits:
    print(hit.concept.name, round(hit.score.score, 3), hit.gate.passed)
    print("  brama:", "; ".join(hit.gate.reasons))

# Aktywna podpowiedź, o co dopytać dalej, aby rozróżnić kandydatów
for s in memory.suggest_next_feature(["faded_print", "streaks"]):
    print(s.feature, round(s.info_gain, 2), "wspiera:", s.supports)
```

## Co dokładnie robi `metaneuron` (i co poprawiono po v0.1)

- **Geometria ze współwystępowania:** cechy w przestrzeni 3D startują na kierunkach bloków (spirala Fibonacciego) i są deterministycznie dociągane na podstawie współwystępowania w pojęciach (`placement="cooccurrence"`), z zachowaniem separacji `>= eps` i pierścienia `[r_min, r_max]`.
- **Skalowalny słownik vs limit meta-neuronu:** `n_max` ogranicza rozmiar słownika przestrzeni, a `world_n_max=24` pilnuje limitu aktywnych cech pojedynczego pojęcia (świata).
- **Wagi ciągłe i ważony Dice:** `weighted_dice` i ważony centroid obsługują niepewne obserwacje (`0 < w < 1`), przy zachowaniu zgodności z trybem binarnym `{0, 1}`.
- **Bramy i lokalny budżet:** brama sprawdza bliskość centroidów (`gate_radius`), budżet globalny (`budget_cap`), budżet lokalny aktywnego świata (`local_budget_cap`), żywy port na tkance (`theta`, `port_radius`, bez fallbacku do martwej tkanki) oraz opcjonalny próg nakładania (`min_dice`).

## Wyniki obiektywnych testów i porównanie z baseline'ami

Polecenie `python -m metaneuron compare --baselines` porównuje pełny model `metaneuron` z prostymi baseline'ami leksykalnymi (`dice_only` oraz `idf_cosine`):

| Baza | Zapytania | `metaneuron` top-1 / MRR / margines | `dice_only` top-1 / MRR / margines | `idf_cosine` top-1 / MRR / margines | Odrzucony szum przez bramę |
|---|---|---|---|---|---|
| `diagnostics` | 4 | 100% / 1.000 / 0.295 | 100% / 1.000 / 0.464 | 100% / 1.000 / 0.509 | — |
| `topics` | 9 | 100% / 1.000 / 0.168 | 100% / 1.000 / 0.286 | 100% / 1.000 / 0.349 | — |
| `benchmark_incidents` | 9 (+2 szum) | 100% / 1.000 / 0.302 | 100% / 1.000 / 0.464 | 100% / 1.000 / 0.550 | **2/2** |

Wnioski uczciwe z pomiarów:
- Na czystych zapytaniach wszystkie trzy metody osiągają 100% `top-1`; proste metryki leksykalne mają większy surowy margines punktowy, bo `metaneuron` wlicza też składowe geometryczno-strukturalne (`geom`, `struct`, `activity`).
- Przewaga `metaneuron` nie polega na „lepszym kosinusie”, tylko na **bramowaniu i wyjaśnialności**: dla zapytań szumowych z niespójnych domen brama (`min_dice` + `gate_radius` + `port_radius`) odrzuca fałszywe trafienia (`2/2`), a sam wynik zwraca jawne powody decyzji i propozycje kolejnych pytań (`suggest_next_feature`).

## Czego projekt świadomie nie robi

- Nie trenuje sieci neuronowej, nie używa GPU ani wektorowych embeddingów LLM.
- Nie zastępuje bazy wektorowej w wyszukiwaniu pełnotekstowym na milionach dokumentów.
- Bazy w `examples/` mają charakter ilustracyjny i testowy.
