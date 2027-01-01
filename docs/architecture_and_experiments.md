# Architektura, Reprezentacja i Eksperymenty (`v1 → v3`)

## 1. Ewolucja architektury (`HexHybridNet`)

Na wczesnym etapie projektu porównywaliśmy 3 rodziny architektur:
- **Pure Hex-GNN** (lokalne przekazywanie wiadomości po 6 krawędziach heksu),
- **Pure Transformer** (globalna uwaga bez indukcyjnego biasu siatki heksagonalnej),
- **Hybrid Hex-GNN + Transformer (`HexHybridNet`)** — **zwycięzca**.

### Co okazało się kluczowe w budowie `HexHybridNet`
1. **Podwójna ścieżka w każdym bloku (`HexHybridFullBlock`):**
   - lokalna gałąź krawędziowa (Hex-GNN po sąsiedztwie 6-kierunkowym) świetnie łapie sieci, moduły, pancerz i walkę wręcz,
   - globalna uwaga po **28 tokenach** (`19` pól planszy + `3` moja ręka + `3` ręka wroga + `2` podsumowania talii + `1` token globalny) z macierzą relacji par `_FULL_SEQ_REL` świetnie obsługuje strzały przez całą planszę, Gaussa, Bombę i interakcje ręka↔plansza.
2. **Nowoczesne komponenty bloku:** **SwiGLU FFN** (2-GEMM, przyjazny dla Tensor Cores i CUDA Graphs) + **QK-Norm** (stabilizuje trening przy głębszych sieciach `10` warstw) + osobny `Dropout(0.25)` na głowach wartości (`value_dropout`), żeby wartość nie przeuczała się szybciej niż polityka.
3. **`DeckSetEncoder` (kodowanie stosów bez wycieku kolejności):**
   - Kafelki pozostałe w stosach zakodowane jako **nieuporządkowany multiset** (Gated Attention Set-Pool ze współdzielonym `tile_embedding`).
   - Gwarancja `0.0` wycieku ukrytej kolejności talii (testowane w `test_engine_v3.py`).
4. **Wyrównanie wymiarów pod Tensor Cores i CUDA Graphs:**
   - W presęcie **`large` (`10.61M`)**: `d_model=288`, `d_edge=96`, `nhead=12` (2 głowy na kierunek heksu), `num_layers=10`, `dim_feedforward=576`, `d_policy_pair=96`.
   - Wszystkie wymiary podzielne przez 16/32; inferencja w MCTS działa przez **CUDA Graphs** z koszykami `(1, 4, 8, 16, 32, 64, 128)` i jednym synchronicznym transferem D2H (`infer_mcts`).

### Presety modeli (`MODEL_PRESETS` w `src/nhex/models/hex_hybrid_net.py`)

| Preset | Parametry | `d_model` | `d_edge` | `nhead` | `layers` | `d_ff` | Zastosowanie |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `compact` | `~0.69M` | `96` | `36` | `6` | `4` | `192` | Szybkie smoke-testy i prototypowanie |
| `medium` | `~1.76M` | `144` | `54` | `6` | `5` | `288` | Szybkie ablacje naukowe (Level-1) |
| **`large`** | **`10.61M`** | **`288`** | **`96`** | **`12`** | **`10`** | **`576`** | **Model produkcyjny (`v2` i `v3`)** |

---

## 2. Co zadziałało vs co odrzuciliśmy (eksperymenty `v3`)

Wszystkie 6 głównych pomysłów zostało przetestowanych na wspólnym, zamrożonym korpusie **612 292 stanów treningowych / 87 778 stanów walidacyjnych** (rozłączne partie, 4 armie NH 3.0) oraz w 128-growych zbalansowanych Arenach (pełne tabele: [experiments_to_try.md](../experiments_to_try.md)).

### ZADZIAŁAŁO (`KEEP` — wdrożone w `HexHybridNet v3`)

| Zmiana | Dlaczego zadziałała | Koszt w MCTS/GUI |
| :--- | :--- | :---: |
| **`E1` Battle-Outcome Aux Head** (`battle_aux_weight = 0.10`) | Przewidywanie przeżywalności 19 pól + obrażeń HQ z `fast_battle`. Najsilniejszy motor polityki: przyspiesza `pol_kl` o `-0.017` i `+1.1..1.3 p.p. top1` już w Ep 1–2; usunięcie `E1` kasowało cały zysk polityki (`E45` vs `E145`). | **0.0%** *(pomijana w `forward()`)* |
| **`E4` KataGo Short-Term Value Aux (`+8` półruchów)** (`st_val_weight = 0.20`) | Przewidywanie `root_val` z MCTS o 8 ruchów później (z własnym `Dropout`). Największy spadek `wdl_nll` (`0.7108 → 0.6773`) i `77.3%` vs `SearchBot(d=3)` w ablacji. Bezkosztowy zapis w self-playu. | **0.0%** *(pomijana w `forward()`)* |
| **`E5` Opponent Next-Cell Policy Aux (20 klas)** (`opp_aux_weight = 0.15`) | Przewidywanie następnego pola/bitwy przeciwnika. Najwyższe `top1` polityki w Level-1 (`64.45%`) i najlepszy wynik `MCTS 24s vs E0 = 56.3%`. | **0.0%** *(pomijana w `forward()`)* |
| **Augmentacja rotacyjna `C6` (`6×` danych)** (`rotate_state_c6`) | Dokładna symetria obrotowa planszy 60° (wraz z kierunkami Kwatermistrza i bitem 7 slotu ataku). Daje 6× więcej różnorodnych widoków bez narzutu na inferencję. | **0.0%** *(tylko trening)* |
| **Dwie głowy wartości: `WDL (3)` + `HQ HP (2)`** | `WDL` uczy się celu nadrzędnego (zwycięstwo niezależnie od różnicy), a mały składnik `score_weight = 0.05 * (hp_me - hp_opp)/20` w MCTS przełamuje remisy i daje gęsty gradient końcówek. | pomijalny |

### NIE ZADZIAŁAŁO (`REJECT` — odrzucone na podstawie twardych danych)

| Pomysł | Co poszło nie tak | Wniosek |
| :--- | :--- | :--- |
| **`E2` Jedna 41-klasowa głowa `P(ΔHP)` + HL-Gauss** | Pogorszyła jednocześnie `pol_kl` (`1.5016` vs `1.4936`), `top1` (`-0.61 p.p.`), `wdl_nll` (`0.7235` vs `0.7108`) i `MCTS24 vs E0` (`46.9%`). Przeliczanie na `atan(ΔHP/6)` wyszło neutralnie (`51.2%`). | W Neuroshimie Hex celem jest binarne W/D/L — nie warto zastępować osobnej głowy WDL rozkładem różnicy HP. |
| **`E3` Twarda ekwiwariancja $C_6$ w wagach** (`C6EquivHexHybridNet`) | Mimo matematycznej perfekcji (`3.58e-7` błędu na 13 etapach i 6 obrotach), sieć była o `+30..55%` wolniejsza (`7.92ms` vs `5.08ms` @ b64) i wyraźnie słabsza (`top1 -1.81 p.p.`, `M24 vs E0 = 43.0%`). | Wąskie gardło pojemności w wagach ekwiwariantnych przegrywa z kretesem z prostą **augmentacją danych `C6`**. |
| **`E6` Korekta szczęścia AIVAT / Control Variates** | Test offline na 192 grach (`4 914` dociągów, `K=16`): `mean |L_k| = 0.155`, ale `Corr(z - V, future_luck) = +0.0805`. Pełny AIVAT (`β=1`) **zwiększył wariancję targetu o `+74.2%`** (`+97.5%` w early/mid), bo błędy sieci `V` kumulują się po ~24 dociągach! Optymalne `β* = 0.08` zredukowało wariancję o **`0.0%`**. | Pomysł sfalsyfikowany w jedno popołudnie przed napisaniem linijki treningu; przy ok. 24 dociągach na partię niedoskonała sieć `V` dokłada więcej szumu niż odejmuje. |
| **Symetria zwierciadlana `D6` (`12×`)** | W NH 3.0 występują **chiralne kafelki** (`out_mobile_armor`, `mol_juggernaut`, `mol_hunter_killer`), których odbicie lustrzane tworzy nieistniejący w grze kafelek. | Zostajemy przy dokładnym **`C6` (`6×`)**. |

---

## 3. Kluczowa lekcja z destylacji / `warmstart.py`

- Na statycznym korpusie shardów (`~600k–1.1M` próbek) głowa **`wdl_head` osiąga minimum walidacyjne już w Epoce 2–3 (`0.582–0.593`, `~74%` acc)**.
- Trenowanie przez 6–10 epok na statycznym zbiorze silnie przeucza wartość (`wdl_val` rośnie o `+0.13 NLL`, z `0.585 → 0.711`), co szkodzi MCTS mimo spadającego `pol_loss`.
- **Zasada dla przyszłych warmstartów (np. `v3 → v4`):** maksymalnie **2–3 epoki** na świeżych shardach, a potem od razu self-play.
