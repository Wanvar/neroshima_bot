# Neuroshima Hex 3.0 AI (`nhex`) — Engineering Knowledge Base

Katalog `docs/` dokumentuje wszystkie kluczowe odkrycia empiryczne, decyzje projektowe, porażki i sprawdzone ustawienia zebrane od początku projektu (od silnika v1 po **Engine v5** z 4 armiami bazowymi NH 3.0 i **`HexHybridNet Large v3 it270`**).

## Spis dokumentów

1. **[architecture_and_experiments.md](architecture_and_experiments.md)** — Architektura `HexHybridNet` (`v1 → v2 → v3`), porównanie GNN vs Transformer vs Hybrid, presety modeli, pełne wyniki eksperymentów `E1–E5`, test AIVAT, symetria `C6` vs `D6` oraz zasady destylacji (`warmstart`).
2. **[training_selfplay_and_hyperparams.md](training_selfplay_and_hyperparams.md)** — Self-play Gumbel AlphaZero, lekcje z LR (dlaczego niższe LR wygrywają i dlaczego skok LR na zimnym buforze psuje zbieżny model), hiperparametry treningu, skalowanie MCTS + Endgame Solver oraz profilowanie pod chmurę (CPU-bound).
3. **[evaluation_engine_and_roadmap_v4.md](evaluation_engine_and_roadmap_v4.md)** — Ewaluacja modeli (kalibracja 8 seedów / 1024 gier: `OSR_k2` + `safe_elo`), audyt zasad NH 3.0, ulepszenie `SearchBot` (`+106 Elo`), pułapki cache Numby oraz plan rozwoju na **`v4`** (pola pustych heksów + `fast_battle` na wejściu, Expecti-MCTS, `--sp-workers`).

---

## Kamienie milowe i aktualny stan SOTA (`2027-01-01`)

| Etap / Checkpoint | Parametry | Próbki (łącznie) | Kluczowy wynik (Arena 4 armie NH 3.0) |
| :--- | :---: | :---: | :--- |
| `Large v2 Anchor` (`it60` po 200+60 it) | `10.49M` | `~4.5M` | `57.0% @ 24s`, `67.2% @ 128s` vs stary `SearchBot(d=3)` |
| `Large v3` Warmstart (`3` epoki na shardach `v2`) | `10.61M` | `1.09M` (stat.) | `val_pol = 1.472`, `wdl_acc = 72.6%`, `vsAnchor(v2) = 56.2%` |
| `Large v3 it100` (koniec Chunk 2) | `10.61M` | `~1.8M` | `70.7%` vs `Large v2 Anchor`, `78.1%` vs stary `S3` |
| **`Large v3 it170` (`anchors/large_v3_it170_anchor.pt`)** | `10.61M` | `3.09M` | **`73.4%` (`+177 Elo`) vs `Large v2 Anchor`**, `62.1%` (`+86 Elo`) vs `it100`, `75.8%` vs nowy `FastNew-S3`, skalowanie `128s vs 32s = 59.8%` (`OSR 76%`, `+69 Elo`) |
| **`Large v3 it270` (`champion_overall.pt` / `latest.pt`)** | `10.61M` | **`4.89M`** | **`57.2%` (`+51 Elo`, `OSR 67.9%`, `safeElo +28.7`, `LOS 99.99%`) vs `it170 Anchor` (`512g @ 32s`)**; **`79.1%` (`+231 Elo`, `OSR 95.8%`, `safeElo +203.8`) vs `FastNew-S3` (`512g @ 32s`)**; rekord `pol_loss = 1.0121` |

### Zalecane ustawienia do gry w GUI (`src/nhex/tools/gui.py`, RTX 3060)
- **Checkpoint:** `runs/az_v5_large_v3_300it/champion_overall.pt` (`it270`) lub `latest.pt`.
- **Budżet (~2–3 s/ruch):** `sims = 256, det = 8` albo `sims = 128, det = 16` (+ aktywny **Endgame Solver** w `PHASE_FINAL`).
