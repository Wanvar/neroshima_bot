# Ewaluacja, Poprawki Silnika i Plan na `v4`

## 1. Kalibracja metryk ewaluacji (`OSR_k2` + `safe_elo`)

### Problem ze zwykłym WR w Neuroshimie Hex
W sparowanych meczach z zamianą stron (ten sam seed talii i matchup) aż **`50%–65%` par kończy się wynikiem `1:1`** — bo konkretne rozdanie talii / matchup narzuca wygraną jednej strony. Przez to między różnymi seedami zwykłe `WR` mocno faluje w stronę `50%` zależnie od tego, ile jednostronnych rozdań wpadło w danej próbce.

### Eksperyment kalibracyjny (`8` niezależnych seedów × `64g @ 32s` = `1,024` gier)

| Pojedynek (`8 × 64g`) | Metryka | Średnia ± Std | Zakres `[min .. max]` | **SNR** | **EffN vs WR** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`it270 vs it170`** (`512g`: `57.2% WR`, `+51 Elo`, `LOS 99.99%`) | `WR` | `57.23 ± 4.49%` | `[50.8 .. 63.3%]` | `1.61` | `1.00×` |
| | `OSR_raw` | `67.78 ± 9.30%` | `[54.6 .. 83.3%]` | `1.91` | `1.41×` |
| | **`OSR_smooth (k=2)`** | **`63.71 ± 7.14%`** | `[53.3 .. 75.0%]` | **`1.92`** | **`1.42×`** |
| | `Penta_Z` | `1.35 ± 0.86` | `[0.17 .. 2.79]` | `1.57` | `0.96×` |
| | `safe_elo (z=1.645)` | `-10.0 ± 30.7` *(512g: `+28.7`)* | `[-50.1 .. +38.9]` | `-0.32` | — |
| **`it270 vs FastNew-S3`** (`512g`: `79.1% WR`, `+231 Elo`, `LOS 100%`) | `WR` | `79.10 ± 4.81%` | `[69.5 .. 83.6%]` | `6.05` | `1.00×` |
| | `OSR_raw` | `95.66 ± 3.09%` | `[90.9 .. 100.0%]` | `14.77` | `5.96×` |
| | **`OSR_smooth (k=2)`** | **`88.17 ± 3.00%`** | **`[84.2 .. 92.3%]`** | **`12.72`** | **`4.42×`** |
| | `safe_elo (z=1.645)` | `+161.7 ± 42.3` *(512g: `+203.8`)* | `[+82.6 .. +208.8]` | `3.83` | — |

### Przyjęty stały standard (commit `5904857`, `src/nhex/bots/arena.py`)
1. **`OSR_k2` = `(WW + WD + 2) / (decisive_pairs + 4)`** — główna metryka rankingu i wyboru `champion_overall`:
   - `1.42× – 4.42×` większa efektywna liczba gier niż `WR`, odporna na seedy z dużym udziałem par `1:1` (np. `seed=83000`: `WR` spadło do `69.5%`, a `OSR_k2` spokojnie trzymało `84.2%`), nie wysyca się na `100%` i tłumi szum małej liczby par (`48g`).
2. **`safe_elo (z=1.645)`** — dolna granica 95% CI z Pentanomial przeliczona na Elo (z korektą Bessela `N-1`):
   - Główna metryka certyfikacji na dużych testach `128g–512g` (np. `it270 vs it170`: **`+28.7 safeElo`**, czyli z 95% pewnością co najmniej `+29 Elo`).
3. **Ewaluacja wyłącznie wobec statycznych celów (`--no-eval-best`):**
   - `HeuristicBot` i `vsBest` usunięte z pętli treningowej (EMA self-play i tak nie używa `best.pt`, a `vsBest` zjadało ~40% czasu ewaluacji przy największym szumie).
   - Ewaluujemy wyłącznie przeciwko **zamrożonemu Anchorowi** (`anchors/large_v3_it170_anchor.pt`) i ulepszonemu **`FastNew-S3`** (`48g @ 24s` co 10 iteracji → >2× szybszy eval).
   - `ΔHQ_HP` służy wyłącznie jako tie-breaker („małe punkty”), nigdy jako główna funkcja celu.

---

## 2. Silnik NH 3.0, `SearchBot` i pułapki inżynierskie

### 6 poprawek zgodności z oficjalną instrukcją NH 3.0 (commit `11eaf8e`, zero zmiany `STATE_LEN=206` i wag!)
1. **Odepchnięcie niezasieciowanego Sztabu wroga:** zdjęte wykluczenie `IS_HQ` w `_pusher_valid_enemies` (blokada `is_netted` pozostała).
2. **Transport na Moduły (i Sztab):** dopuszczone `CAT_MODULE` (bez samego siebie i zasieciowanych).
3. **Medyk na Moduły + łańcuch `U ← M1 ← M2`:** w łańcuchu odrzucany jest końcowy `M2`, a `M1` zostaje na planszy (z ochroną przed cyklem `M1 ↔ M2`).
4. **Medyk kasuje tylko JEDEN atak jednego wroga (1 krawędź, 1 faza):** odtwarzane per `(src, d)` bez dodatkowych bajtów stanu; cios + strzał Uniwersalnego Żołnierza z tej samej ścianki = **1 atak**.
5. **Kwatermistrz na jednostkach wielofazowych:** `ACT_END` pomija QM tylko w bieżącej fazie (`CFLAG_QM_SKIP_RAW`), dopiero użycie (`ACT_MOVE`) blokuje `CFLAG_QM_DONE` na resztę bitwy.
6. **3-bitowa maska zużytych slotów ataków (`bit 0, bit 1, bit 7` w `COL_FLAGS`):** zastąpiła zwykły licznik (który błędnie pozwalał CKM `(2,1)` po stracie Zwiadowcy w `3` strzelać w `2` zamiast w `1`). Teraz CKM strzela dokładnie w `[3, 1]`, a dodatkowy atak Matki/Posterunku nigdy się nie dubluje; bit `7` (`0x80`) jest bezpiecznie obsługiwany także w `rotate_state_c6`.

### Ulepszenie `SearchBot` (`FastNew-S3`, commit `3f74456`)
- Dodanie **alfa-beta**, **rozwiązywania podetapów** (`Push Back`, `Move`, `Transport`, `Mobility`, `Bomb`, `Sniper`) bez zjadania `depth`, zachowywania `ACT_SELECT`/`ACT_TOKEN` w belce, ważenia przeżywających jednostek oraz osobnej oceny `PHASE_FINAL`.
- **Zysk:** **`+106 Elo` (`64.8% WR`, `OSR 85.7%`, `Z=+2.90`)** vs stary `SearchBot(d=3)` i zbicie wyniku `it170` na tym samym seedzie z `85.2% → 75.8%`, przy czasie `~19 ms/ruch`.

### Pułapka cache Numby (`.nbc` / `.nbi`)
- Numba nie unieważnia automatycznie cache skompilowanych funkcji z `battle.py`/`rules.py`, jeśli zmienią się wyłącznie tablice importowane z `tiles.py`!
- Rozwiązanie: auto-inwalidacja cache po hashu `tiles.py` (`357ba96`) + ręczne czyszczenie `*.nbc`/`*.nbi` przy dużych zmianach w silniku.

---

## 3. Roadmapa na „final bossa” **`v4`**

Kiedy `Large v3` osiągnie swój praktyczny sufit (obecnie `it270`, można jeszcze dociągnąć do `it300` dla domknięcia ~5.4M próbek), kolejny duży skok jakości nie wymaga zmiany fundamentalnej architektury, lecz **4 konkretnych dźwigni specyficznych dla Neuroshimy Hex**:

1. **[ZROBIONE & ZAMROŻONE — `HexHybridNet v4`] Pola taktyczne pustych heksów + dokładne kanały `fast_battle` na wejściu (`encode/full.py`) + Cykliczna 6-ścienna głowa polityki (`hex_hybrid_net.py`):**
   - Zweryfikowane w ścisłych testach A/B na `1.63M` shardów: **`Medium v4` (`1.8M` wag, 0 iteracji self-playu) pokonał `Large v3 it270` (`10.6M` wag, 270 iteracji) wynikiem `57.4%` (`+52 Elo`, `safeElo +9.5`, `LOS 97.8%`)**, a cykliczna 6-ścienna głowa polityki dołożyła kolejne **`+40 Elo` na czystej polityce (`55.8%` z `512g`, `LOS 99.94%`)** bez spowolnienia MCTS. Szczegóły i odrzucone ablacje (B, C) w [architecture_and_experiments.md](architecture_and_experiments.md).
2. **[Zastąpienie determinizacji PIMC] Gumbel + Expecti-MCTS (Chance Nodes + Progressive Widening + Common Random Numbers):**
   - Ponieważ w NH 3.0 ręce są jawne, gra jest **stochastyczną grą z pełną informacją** (jak Backgammon, nie Poker).
   - Jedno wspólne głębokie drzewo na bieżącą deterministyczną turę + węzły losowe (Chance Nodes) tylko na `_end_turn` z dzielonymi losowaniami (CRN) między akcjami korzenia. Zero jasnowidzenia, 5–8× głębsza analiza bieżącej tury w GUI i brak halucynacji `det=1` w self-playu.
   - W `v4` opcjonalnie **Afterstate Value** (ocena stanu tuż przed dociągiem przeciwnika w jednym przejściu GPU).
3. **[Jakość self-playu `v4`]:**
   - Warm-start `v4` (2–3 epoki!) na gotowych ~`5M` czystych shardach z `Large v3` (start od razu powyżej poziomu `v3`),
   - Wyższy Playout Cap (`128s @ 15%` + `8s @ 85%`),
   - **Destylacja Endgame Solvera w `PHASE_FINAL`** podczas self-playu (bezszumowe targety końcówek cofające się w drzewie do tur 20–26),
   - **KataGo Surprise Weighting** (większa waga gradientu tam, gdzie MCTS skorygował sieć).
4. **[Przepustowość lokalna i chmura]:**
   - Wieloprocesowy self-play **`--sp-workers N`** (`2–3` lokalnie = `~2×` szybciej na RTX 3060; `8–12` na maszynie Vast.ai/TensorDock `32 vCPU + RTX 3090/4090` = `~500 g/min`, pełne `300k` gier w ~8–10h za ~\$3–5).
