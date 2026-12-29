# Eksperymenty do wypróbowania (`HexHybridNet v3` / Self-Play R&D) — WYNIKI I WERDYKTY

Dokument zbiera wszystkie 6 eksperymentów przetestowanych na zamrożonym korpusie **612 292 stanów treningowych (`it161..195`) / 87 778 stanów walidacyjnych (`it196..200`, rozłączne gry)** z 4 armii bazowych NH 3.0 (`Large v2`, 64s MCTS), wraz z twardymi werdyktami (`KEEP` / `REJECT`) i wdrożeniem zwycięskich zmian w **`HexHybridNet v3` (`arch_version=3`)**.

---

## Podsumowanie wyników i werdyktów (wszystkie 6 eksperymentów)

| # | Eksperyment | Metoda weryfikacji | Kluczowy wynik | Narzut w MCTS/GUI | Werdykt |
|---|---|---|---|---|---|
| **1** | **Battle-Outcome Aux Head** (`fast_battle` przeżywalność 19 pól + dmg HQ) | Level-1 + Level-2 (`Med` & `Large`) | **Najsilniejszy motor polityki**: w Ep 1–2 przyspiesza `pol_kl` o `-0.017` (`+1.07..+1.31 p.p. top1`), `Pol128 vs E0 = 53.5%`, usunięcie `E1` kasuje cały zysk polityki (`E45` vs `E145`). | **0.0%** (pomijana w `forward()`) | **KEEP (`v3`)** |
| **2** | **Jedna 41-klasowa głowa `P(ΔHP)` + HL-Gauss** | Level-1 (`E2_hp_dist41`) | Pogarsza `pol_kl` (`1.5016` vs `1.4936`), `top1` (`-0.61 p.p.`), `wdl_nll` (`0.7235` vs `0.7108`) i MCTS24 (`46.9% vs E0`). Sam wzór `atan(ΔHP/6)` bez retreningu: `51.2%` (neutralny). | ~0% | **REJECT** |
| **3** | **Prawdziwa ekwiwariancja $C_6$ w wagach** (`C6EquivHexHybridNet`) | Test matematyczny (`3.58e-7`!) + Level-1 (`E3_c6_equiv`) | Matematycznie idealna (`3.58e-7` na 13 etapach i 6 obrotach), ale wolniejsza (`b64: 7.92ms` vs `5.08ms`) i wyraźnie słabsza (`top1 -1.81 p.p.`, `M24 vs E0 = 43.0%`, `vs S3 = 46.9%`). Augmentacja C6 (`rotate_state_c6`) wygrywa z ogromną przewagą! | `+30..55%` | **REJECT** |
| **4** | **KataGo Short-Term Value Aux (`V(s_{t+8})`)** | Level-1 (`E4_short_term_val`) + Level-2 | Największy spadek `wdl_nll` w Level-1 (`0.7108 -> 0.6773`, `brier -0.0301`) oraz **`77.3%` (`49/1/14`) vs SearchBot(d=3)**! W self-playu zero dodatkowego kosztu GPU (używa `root_val` z MCTS). | **0.0%** (pomijana w `forward()`) | **KEEP (`v3`)** |
| **5** | **Opponent Next-Cell Policy Aux (20 klas)** | Level-1 (`E5_opp_policy_aux`) + Level-2 | Najwyższe `top1` polityki w Level-1 (`64.45%`), mocny spadek `wdl_nll` (`-0.0213`) i najlepszy wynik `M24 vs E0 = 56.3%` (`36/0/28`). W self-playu zero dodatkowego kosztu (zapis z historii akcji). | **0.0%** (pomijana w `forward()`) | **KEEP (`v3`)** |
| **6** | **Korekta szczęścia AIVAT / Control Variates** | Level-0 (192 gry, `4 914` dociągów, `K=16`) | **Sfalsyfikowany bez treningu:** `mean |L_k| = 0.155` (`0.207` dla Bomby/Granatu), ale `Corr(z-V, future_luck) = +0.0805`. Pełny AIVAT (`β=1`) **zwiększa wariancję o `+74.2%`** (`+97.5%` w early/mid), bo błąd sieci sumuje się po ~24 dociągach; optymalne `β*=0.08` redukuje wariancję o **`0.0%`**. | `+8%` w self-playu | **REJECT** |

---

## Tabela szczegółowa — Level-1 (6 epok, `Medium`, 612k train / 88k val)

| Wariant | Params | `pol_kl` ↓ | `top1` ↑ | `wdl_nll` ↓ | `wdl_acc` ↑ | `brier` ↓ | `dHP_mae` ↓ | `1fwd / b64` | `Pol128 vs E0` | `M24 vs E0` | `M24 vs S3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0_baseline_v2` | 1.73M | 1.4936 | 64.18% | 0.7108 | 71.18% | 0.7237 | 2.95 | 2.14 / 5.08 ms | — | — | 61.7% |
| **`E1_battle_aux`** | 1.74M | **1.4912** | **64.38%** | **0.7009** | **71.81%** | **0.7066** | **2.89** | 2.16 / 5.25 ms | **53.5%** | 50.0% | 56.3% |
| `E2_hp_dist41` | 1.74M | 1.5016 | 63.57% | 0.7235 | 71.54% | 0.7241 | 2.90 | 2.23 / 5.08 ms | 50.8% | 46.9% | 58.6% |
| `E3_c6_equiv` | 0.72M | 1.5194 | 62.37% | 0.7404 | 71.31% | 0.7328 | 2.97 | 2.79 / 7.92 ms | 48.1% | 43.0% | 46.9% |
| **`E4_short_term_val`** | 1.73M | 1.4977 | 64.01% | **0.6773** | **72.18%** | **0.6936** | **2.90** | 2.22 / 5.41 ms | 46.5% | 47.7% | **77.3%** |
| **`E5_opp_policy_aux`** | 1.75M | **1.4929** | **64.45%** | **0.6895** | **71.63%** | **0.7049** | **2.90** | 2.23 / 5.10 ms | 44.5% | **56.3%** | 50.0% |

---

## Tabela szczegółowa — Level-2 (walidacja po każdej epoce `1..4`, `Medium` i `Large 10.5M`)

Walidacja co epokę ujawniła kluczowy fakt: na statycznym zbiorze `6 720` gier głowa `wdl_head` osiąga minimum już w **Epoce 2–3 (`0.582–0.593`, `~74%` acc)** i po 4–6 epokach przeucza się (do `0.66–0.72`). W reżimie **self-playu (`1–2` przejścia przez świeże gry)** `v3 (E1+E4+E5)` wygrywa zdecydowanie szybciej zarówno na `Medium`, jak i na `Large`:

| Model | Ep 1 `pol` (`top1`) / `wdl` | Ep 2 `pol` (`top1`) / `wdl` | Ep 3 `pol` (`top1`) / `wdl` | Ep 4 `pol` (`top1`) / `wdl` |
|---|---|---|---|---|
| `Med_v2_4ep` | `1.640` (`56.0%`) / `0.6087` | `1.569` (`59.8%`) / `0.5915` | `1.524` (`62.6%`) / `0.5823` | `1.510` (`63.1%`) / `0.5931` |
| **`Med_v3_E145`** | **`1.622` (`56.6%`)** / `0.6166` | **`1.551` (`60.9%`) / `0.5861`** | **`1.512` (`63.0%`)** / `0.5904` | **`1.501` (`63.7%`)** / `0.6134` |
| `Med_v3_E45` (bez E1) | `1.637` (`56.5%`) / `0.6122` | `1.563` (`60.0%`) / `0.5970` | `1.521` (`62.5%`) / `0.5932` | `1.510` (`63.1%`) / `0.6127` |
| `Large_v2_4ep` (`10.49M`) | `1.623` (`56.6%`) / `0.6085` | `1.546` (`61.2%`) / `0.5847` | `1.503` (`63.9%`) / `0.5930` | `1.492` (`64.4%`) / `0.6264` |
| **`Large_v3_4ep`** (`10.61M`) | **`1.605` (`57.9%`) / `0.5998`** | **`1.534` (`61.9%`)** / `0.5919` | **`1.497` (`64.0%`)** / `0.6077` | **`1.489`** (`64.1%`) / `0.6663` |

### 128-meczowe zbalansowane Areny (16 matchupów × sparowane zamiany stron)

| Mecz | Wynik A | W/D/L | Śr. HP | Komentarz |
|---|---:|---|---|---|
| `Med_v3` vs `Med_v2` (`PolicyBot 128g`) | **51.95%** | `64/5/59` | `13.0 vs 12.6` | Polityka `v3` wygrywa |
| `Large_v3` vs `Large_v2` (`PolicyBot 128g`) | **53.52%** | `67/3/58` | `13.9 vs 13.2` | Wyraźna wygrana polityki `v3` na 10.5M |
| `Med_v3` vs `Med_v2` (`MCTS 24s, 128g`) | 48.05% | `59/5/64` | `12.0 vs 12.0` | W Ep 3 na statycznym zbiorze `v3` lekko przeuczył `v_feat` (`wdl 0.590` vs `0.582`) |
| `Large_v3` vs `Large_v2` (`MCTS 24s, 128g`) | 48.05% | `61/1/66` | `12.6 vs 12.1` | To samo w Ep 3 (`wdl 0.608` vs `0.593`); w produkcyjnym `v3` dodano `Dropout(0.25)` przed `st_val_head` |
| `Large_v2 (24s)` vs `SearchBot(d=3, b=8)` (`128g`) | 64.84% | `82/2/44` | `12.0 vs 10.7` | 3-epokowa destylacja bije nawet `it200-24s` (`60.2%`)! |
| `Large_v3 (24s)` vs `SearchBot(d=3, b=8)` (`128g`) | 58.98% | `75/1/52` | `11.2 vs 10.6` | — |
| **`Large_v3 (128s)` vs `SearchBot(d=3, b=8)` (`64g`)** | **75.00%** | **`47/2/15`** | **`12.6 vs 9.5`** | **Najwyższy wynik w historii projektu przeciw `SearchBot(d=3)`!** |
| `Large_v3` `atan(ΔHP/6)` vs liniowy (`MCTS 24s, 128g`) | 51.17% | `65/1/62` | `12.9 vs 12.8` | Neutralny / lekko dodatni w granicach szumu |

---

## Co zostało wdrożone w `HexHybridNet v3` (`arch_version=3`)
1. `src/nhex/models/hex_hybrid_net.py`: dodano 3 treningowe głowice pomocnicze (`battle_surv_head`, `battle_hq_head`, `st_val_head` z własnym `Dropout`, `opp_cell_head` + `opp_global_head`) — **całkowicie pomijane w `forward()` / MCTS / CUDA Graphs (`0.00 ms` narzutu)**, pełna kompatybilność wsteczna z `arch_version=1, 2`.
2. `src/nhex/train/aux_targets.py`, `shards.py`, `selfplay_az.py`: natywne wyliczanie `E1` w Numbie (`~0.06s/iter`) oraz bezkosztowe zapisywanie `E4` (`root_val` z MCTS) i `E5` (akcja przeciwnika) w `ReplayBuffer` i shardach `.npz`, z flagami CLI `--battle-aux-weight 0.10`, `--st-val-weight 0.20`, `--opp-aux-weight 0.15`.
3. `src/nhex/models/compat.py` i `src/nhex/bots/neural_bot.py`: automatyczne wykrywanie `arch_version` (`1 / 2 / 3`) dla pełnej zgodności checkpointów w GUI i na Arenie.

---

## Dalsze pomysły pipeline'owe (do wdrożenia przy kolejnym dużym treningu)
- **Asynchroniczna ewaluacja kandydata na `best.pt` (osobny proces w tle):** obserwuje nowe snapshoty co 5 iteracji bez zatrzymywania głównego self-playu (`NUMBA_NUM_THREADS=2..4`).
- **Destylacja z shardów (`warmstart.py`) — maks. 3 epoki zamiast 10:** Level-2 pokazał jednoznacznie, że 6–10 epok na statycznym zbiorze przeucza `wdl_head` o `+0.13 NLL` (`0.585 -> 0.711`), podczas gdy 3 epoki dały `64.8%` vs `S3` przy `24s` i `75.0%` przy `128s`!
- **Historical / Anchor Self-Play (PFSP-lite):** `10–15%` gier przeciw starszym snapshotom z `policy_mask = 0` dla starszego gracza (szczególnie przydatne po dodaniu kolejnych armii).
