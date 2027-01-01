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

- Na statycznym korpusie shardów (`~600k–1.6M` próbek) głowa **`wdl_head` osiąga minimum walidacyjne już w Epoce 2–3 (`0.555–0.585`, `~74%` acc)**.
- Trenowanie przez 6–10 epok na statycznym zbiorze silnie przeucza wartość (`wdl_val` rośnie o `+0.13 NLL`, z `0.585 → 0.711`), co szkodzi MCTS mimo spadającego `pol_loss`.
- **Zasada dla przyszłych warmstartów (np. `v3 → v4`):** maksymalnie **2–3 epoki** na świeżych shardach, a potem od razu self-play.

---

## 4. Przełom `HexHybridNet v4` (Pillar #4) i ablacje jednostkowe (`v4` vs `v3` vs `it270`)

Wszystkie testy przeprowadzono w ścisłej kontroli na 90 najnowszych czystych shardach po łatkach NH 3.0 (`iter_0181..0270`, **`1 627 908` próbek**, walidacja chronologiczna na nieoglądanych `97 675` stanach z `iter_0266..0270`, `epochs=3`, `bs=512`, `lr=8e-4`, `seed=42`, preset `medium` `~1.8M–2.05M` wag).

### A. Główny skok: `Medium v4` (pola taktyczne + dokładny `fast_battle` na wejściu) vs `Medium v3 control` vs `Large v3 it270` (`10.6M` wag!)
- **Kanały wejściowe `v4` (`board_tactical[19, 24]` + `global_tactical[8]`, opt-in `include_v4=True` — 0% narzutu dla `v1–v3`):**
  - Puste i zajęte heksy: `is_empty`, 7 przyjaznych aur (`+M/+R/+I/Medyk/Transport/QM/Extra`), 7 wrogich zagrożeń (`Sieć/Sabotażysta/Scoper/melee/ranged LOS/Gauss/max_init`), 4 własne pokrycia, **2 kanały „bodyguard LOS” dla Sztabów** oraz **3 kanały dokładnego `battle.fast_battle()`** (`survives`, `dmg_taken`, `rem_hp_ratio`).
  - Globalnie: obrażenia Sztabów, pozostałe HP Sztabów, **flagi natychmiastowego lethala** i różnica przeżywających jednostek.
- **Koszt inferencji na `Large` (`10.75M` vs `10.61M`, CUDA Graphs bf16):** `encode(64)` `0.133 -> 0.452 ms`, **`infer_mcts(64)` `13.25 -> 13.88 ms` (`+4.8%`)**.
- **Wyniki (`1 152` gier na Arenie):**
  - Walidacja `wdl_loss`: `0.5710` (`Med-v3`) → **`0.5548` (`Med-v4`, `-0.0162` NLL, `+0.7 p.p.` acc)**; `hq_loss`: `0.0736 -> 0.0716`.
  - `Med-v4` vs `Med-v3` **Value1Ply (`128g`)**: **`59.8% WR` (`+69 Elo`) | `OSR_k2 70.0%` | `safeElo +26.4` (`LOS 99.6%`)**.
  - `Med-v4` vs `Med-v3` **MCTS `24s+S` (`256g`)**: **`54.9% WR` (`+34 Elo`) | `OSR_k2 60.0%` (`LOS 95.0%`)**.
  - **`Med-v4` (`1.8M`, 0 iteracji self-playu!) vs `Large v3 it270` (`10.6M`, 270 iteracji!) (`128g @ 24s+S`)**: **`57.4% WR` (`+52 Elo`) | `OSR_k2 64.5%` | `safeElo +9.5` (`LOS 97.8%`)** (podczas gdy kontrolny `Med-v3` na tych samych rozdaniach zremisował `50.4% WR` / `OSR 50.0%`!).
  - `Med-v4` vs `FastNew-S3` (`128g`): **`77.7% WR` | `OSR_k2 90.9%` | `safeElo +164.1`** (vs `Med-v3`: `74.2% WR` / `safeElo +132.7`).

### B. Ablacje jednostkowe na bazie `Med-v4` (jedna zmiana naraz!)

| Ablacja | `val` (`pol` / `wdl` / `top1`) | PolicyBot vs `Med-v4` | Value1Ply vs `Med-v4` | MCTS `24s+S` vs `Med-v4` | Decyzja |
|---|---|---|---|---|---|
| **Baseline `Med-v4`** | `1.5125` (`1.0883` / `0.5548` / `73.5%`) | — | — | — | Baza |
| **A: Cykliczna głowa polityki 6-ścienna** (`use_cyclic_policy`) | `1.5114` (**`1.0857`** / `0.5569` / **`73.9%`**) | **`55.8% WR` (`512g`!) · `OSR 65.0%` · `safeElo +20.2` (`LOS 99.94%`)** | `50.4%` (`128g`) | **`51.1%` (`512g`, `252/19/241`)**; vs `it270`: **`56.6%` (`safeElo +8.4`, `LOS 97.8%`)** | **PRZYJĘTA do finalnego `v4`** (`+40 Elo` na czystej polityce, `0%` spowolnienia w MCTS) |
| **B: +18 kierunkowych promieni/pancerza + Klaun + `n_empty`** | `1.5147` (`1.0890` / `0.5569` / `73.6%`) | `52.0%` (`256g`, `LOS 76%`) | **`43.0%` (`128g`, `LOS 3.9%`!)** | `48.8%` (`256g`, `LOS 33%`) | **ODRZUCONA** (rozmywa czyste 24 kanały `v4`, psuje głowę V) |
| **C: Głowa `E1_real` (prawdziwa następna bitwa)** | `1.5097` (`1.0844` / `0.5566` / `73.8%`) | `52.7%` (`256g`, `LOS 84%`) | `55.1%` (`128g`, `LOS 90%`) | `51.4%` (`256g`, `LOS 71%`) | **ODRZUCONA** (z A w `AC_final` pogorszyła `wdl` do `0.5579` i dała `43.0%` V1 / `47.5%` MCTS — kolizja na wąskim gardle `v_feat`) |

### C. Ostateczna, zamrożona architektura **`HexHybridNet v4`** (`arch_version=4`)
- **Wejście:** `board_feats[19, 82]` + `board_tactical[19, 24]` + `global_feats[47]` + `global_tactical[8]` + `hands` + `deck_stats`.
- **Backbone:** Dual-branch HexGNN (`W_dir[6]`) + Rel-Biased SDPA (`REL[32]`) + SwiGLU + QK-Norm.
- **Głowa polityki:** Cykliczna 6-ścienna głowa `place`/`move` (`rot_gather[6,6]` dopasowująca wszystkie 6 ścianek kafelka `(r+s)%6` jednocześnie).
- **Głowy wartości & treningowe aux:** `wdl_head` + `hq_hp_head` + treningowe `E4 (st_val)` i `E5 (opp_cell)` (bez zbędnego `E1`).
- **Kompatybilność wsteczna:** `v1 / v2 / v3` oraz starszy `v4-nocyclic` są w 100% automatycznie wykrywane i obsługiwane przez `compat.py` i `neural_bot.py`.
