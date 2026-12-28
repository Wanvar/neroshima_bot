"""
nhex.bots.random_bot: uniform random legal action baseline.
"""
from __future__ import annotations

import numpy as np

from .. import defs
from ..engine import rules
from .base import Bot


class RandomBot(Bot):
    def __init__(self, name: str = "RandomBot"):
        self.name = name
        self._actions = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)

    def select_action(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = int(rules.legal_actions(state, self._actions))
        if n <= 0:
            raise ValueError("RandomBot called on a terminal or invalid state with 0 legal actions")
        idx = int(rng.integers(n))
        return self._actions[idx].copy()
