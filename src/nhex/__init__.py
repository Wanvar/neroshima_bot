"""
nhex: Numba-compiled simplified Neuroshima Hex engine.

Keep package __init__ lightweight so importing `nhex.defs` or `nhex.engine`
never eagerly pulls in the Python facade (`nhex.game`) or rendering tools.
"""
from . import defs

__all__ = ["defs"]
