"""
Entry point for Neuromer 1M battle mock training.

Delegates to `src.nhex.train.battle_mock` (new Numba engine + encode.v2 + Neuromer).
Works when run directly from PyCharm or CLI regardless of working directory.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nhex.models.neuromer import Neuromer  # noqa: E402, F401
from src.nhex.train.battle_mock import main  # noqa: E402

if __name__ == "__main__":
    main()
