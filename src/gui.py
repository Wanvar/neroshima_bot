"""Convenience entry point to launch the Neuroshima Hex Engine v3 GUI."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nhex.tools.gui import main

if __name__ == "__main__":
    main()
