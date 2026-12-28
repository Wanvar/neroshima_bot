"""
Entry point for directional HexGNN 1M battle mock training.

Delegates to `src.nhex.train.battle_mock` with `--model hexgnn`, using the exact
same cached dataset (`data/battle_1m`), target scaling, and evaluation as Neuromer.
Works when run directly from PyCharm or CLI regardless of working directory.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nhex.models.hex_gnn import HexGNN  # noqa: E402, F401
from src.nhex.train.battle_mock import main  # noqa: E402

if __name__ == "__main__":
    main(default_model="hexgnn")
