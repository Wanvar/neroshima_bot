# Self-Play, Hiperparametry Treningu i Skalowanie

## 1. Najważniejsze odkrycie treningowe: Learning Rate i stabilność bufora

Największe skoki siły `Large v3 (10.61M)` przyszły nie ze zwiększania liczby warstw, lecz z **obniżenia LR i poszanowania stanu AdamW + pełnego bufora**:

### Empiryczna krzywa LR w `Large v3` (`runs/az_v5_large_v3_300it`)
1. **Chunk 1 (`Iter 1..60`, `lr = 2.0e-4 → 1.79e-4`):**
   - `pol_loss` utknął na płaskowyżu **`~1.25–1.27`**, siła urosła umiarkowanie (`best60 = it40`, `vsAnchor(v2) = 63.3%`).
2. **Chunk 2 (`Iter 61..120`, `--override-lr 1.2e-4 → 8.8e-5`):**
   - Po obniżeniu LR `pol_loss` natychmiast przełamał `1.25 → 1.204`, `it100` wyprzedził `it40` (`vsAnchor(v2) = 70.7%`).
3. **Chunk 3 (`Iter 121..180`, `--override-lr 8.8e-5 → 4.4e-5`):**
   - **Największy skok jakości w Phase 1:** `pol_loss` spadł z `1.204 → 1.127`, a **`it170` zmiażdżył `it100` o `+86 Elo` (`62.1%` na 128g)** i `Large v2 Anchor` o **`+177 Elo` (`73.4%`)**!
4. **Nieudany eksperyment z restartem bufora + podbiciem LR (`az_v5_large_v3_phase2`, przerwany na `Iter 21`):**
   - Start z wag `it170` na **pustym buforze (`48k`)** ze **zresetowanym AdamW** i podbitym **`lr = 1.3e-4`** (3.4× wyżej niż `3.8e-5`) spowodował **natychmiastową degradację**:
     - `pol_loss` wzrósł z `1.118 → 1.185`, `wdl` przeuczył się na małym buforze (`0.587 → 0.500`),
     - `vsAnchor(it170)` spadło `49.2% → 42.2%`, a `vsS3` spadło **`80.5% → 57.8%`** (ujemne sprzężenie zwrotne: osłabiony aktor generował słabsze gry do świeżego bufora).
5. **Płynna kontynuacja (`Iter 181..270`, `--resume` z pełnym buforem `500k` + stanem AdamW + obniżony `lr = 3.8e-5 → 3.0e-5`):**
   - **Natychmiastowy efekt odwrotny:** zero załamania, bufor `500k` naturalnie wymienił się na gry z załatanego silnika w ~28 iteracji przy `recency = 0.85`,
   - `pol_loss` spadł z `1.134` aż do **`1.0121`** (rekord projektu!),
   - **`it270` pokonał `it170` o kolejne `+51 Elo`** (`57.2% WR`, `OSR 67.9%`, `safeElo +28.7`, `LOS 99.99%` na `512g`), a przeciwko silniejszemu `FastNew-S3` wbił **`79.1% WR` (`OSR 95.8%`, `+231 Elo`)**!

### Złote zasady LR dla `HexHybridNet` (10M Transformer+GNN)
- **Niższe LR jest zaskakująco skuteczne nawet we wczesnej fazie:** przy `batch_size = 256` dla `10.6M` Transformera `2.0e-4` jest już górną granicą szumu; prawdziwe „sweet spoty” to **`1.0e-4 – 1.2e-4`** na starcie po warmstarcie, **`6e-5 – 8e-5`** w środku i **`2.5e-5 – 4.0e-5`** w fazie dopracowania.
- **Nigdy nie skacz z LR 3× w górę na już zbieżnych wagach ze świeżym AdamW i małym buforem.** Jeśli trzeba przejść na czysty bufor bez stanu AdamW, zacznij od niskiego LR (`~4e-5 – 6e-5`) lub zachowaj bufor i pozwól oknu KataGo + `recency = 0.85` naturalnie go wymienić.

---

## 2. Sprawdzone hiperparametry produkcyjne (`selfplay_az.py`)

| Parametr | Wartość produkcyjna | Dlaczego taka |
| :--- | :---: | :--- |
| `batch_size` | `256` | Optymalna równowaga stabilności gradientów i prędkości BF16/TF32 na RTX 3060 |
| `replay_ratio` | `2.0` (`~140` kroków/iter) | Zapobiega przeuczeniu na małym buforze; dynamiczne kroki proporcjonalne do nowych próbek |
| `buffer` (okno KataGo) | `120,000 → 500,000` (`α = 0.75`) | Rośnie razem z liczbą gier; `500k` próbek (~28 iteracji) stabilizuje głowę wartości |
| `recency_power` | `0.85` | Lekko faworyzuje najświeższe gry bez tracenia różnorodności starszych pozycji |
| `ema_decay` | `0.70` *(na iterację!)* | Ciągły aktor EMA (`0.7·stary + 0.3·nowy`) eliminuje zastoje klasycznego gatingu AlphaZero |
| `value_weight` / `wdl_ls` | `0.75` / `0.05` | `wdl_label_smoothing = 0.05` leczy nadmierną pewność (`|v| > 0.9`) i poprawia kalibrację MCTS |
| `c_scale` (Gumbel) | `0.25` | Przeskalowane pod `Q ∈ [-1, 1]` (domyślne `1.0` było za miękkie dla rozróżnienia dobrych ruchów) |
| `gumbel_scale` (szum) | `0.55 / 0.15 / 0.05` | Różnorodność w otwarciu (tury < 12), ostrość w midgame (`0.15`), niemal czysta gra w końcówce (`0.05`) |
| **Playout Cap (KataGo)** | **`64s @ 25%` + `8s @ 75%`** | `policy_mask = 1` tylko na pełnych przeszukaniach (`64s`); średnio `22` simy/ruch (~`52–65 g/min`) |
| **Historical / Anchor SP** | **`15%` gier @ `16s`** (`pool=12`, `25%` Anchor) | Chroni przed zapominaniem i cyklami kamień-papier-nożyce; `policy_mask = 0` i `opp_next_valid = 0` na ruchach rywala |
| `weight_decay` | `1e-4` | Standardowa regularyzacja AdamW |

---

## 3. Skalowanie MCTS i wpływ Endgame Solvera (empiryczne pomiary na `it170`)

| Test (`paired 4-army Arena`) | Gry | WR (W/D/L) | ΔElo | OSR | Pentanomial | `Z` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`it170 128s+S` vs `32s+S`** | `128g` | **59.77%** (`74/5/49`) | **+68.7** | **76.0%** (`19/25`) | `[17, 2, 39, 1, 5]` | **+2.75** |
| **`it170 32s+S` vs `32s noS`** | `128g` | **57.42%** (`70/7/51`) | **+52.0** | **69.2%** (`18/26`) | `[14, 4, 38, 3, 5]` | **+2.14** |
| **`it170 128s+S` vs `128s noS`** | `64g` | **54.69%** (`34/2/28`) | **+32.7** | **63.6%** (`7/11`) | `[7, 0, 21, 0, 4]` | `+0.90` |

- **Wniosek 1:** Sieć `Large v3` świetnie skaluje się z głębokością przeszukiwania (`+69 Elo` za 4× więcej symulacji) — to bezpośredni dowód dobrej kalibracji głów `policy` i `value`.
- **Wniosek 2:** Dokładny alpha-beta **Endgame Solver** w `PHASE_FINAL` daje `+52 Elo` za darmo przy `32s` i wciąż `+33 Elo` przy `128s`.

---

## 4. Przepustowość, wąskie gardła i strategia chmury

- **Profil lokalny (RTX 3060 12 GB):** `~52–65 gier/min` (`~3,300–3,800 gier/h`), ok. **`90%` czasu to self-play (`~215s`), tylko `10%` to trening GPU (`~21s`)**.
- **Wąskie gardło:** wewnątrz self-playu GPU stoi na `~20–35%`, bo **jeden proces Pythona** napędza pętle MCTS w Numbie (`CPU-bound`).
- **Wniosek pod chmurę:**
  - Nie opłaca się wynajmować drogich A100/H100 bez wieloprocesowego self-playu.
  - Optymalny profil maszyny to **`24–32+` szybkich wątków CPU** (`Ryzen 9 7950X/9950X`, `Threadripper`, `EPYC Genoa` — unikać starych Xeon E5 / EPYC Naples!) + **jedno GPU Ampere/Ada 12–24 GB VRAM** (`RTX 3090 / 4070Ti / 4090 / A4000`) na **Vast.ai** (`cpu_cores_effective >= 24`, `1/1 GPU`) lub **TensorDock** (suwak vCPU à la carte).
  - Ponieważ `Large v3` zajmuje tylko `~500 MB VRAM` na instancję, dodanie **`--sp-workers 8..12`** w `selfplay_az.py` pozwoli wyciągnąć **`~450–700 g/min` (`8×–11×` szybciej)** — cały superludzki run `300k` gier zamknie się w `~8–10h` za `~$3–5`.
  - Ta sama flaga `--sp-workers 2..3` przyspieszy też lokalny trening na RTX 3060 ok. `2×`.
