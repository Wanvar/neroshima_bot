"""
Quick launcher for the interactive Neuroshima Hex CLI.
Run directly from PyCharm or terminal: `python src/play.py`
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nhex.tools.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
