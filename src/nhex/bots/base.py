"""
nhex.bots.base: unified Bot interface shared by baseline bots, MCTS, and neural checkpoints.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .. import defs


class Bot(ABC):
    name: str = "Bot"

    def reset(self) -> None:
        """Optional hook called at the start of each new game."""

    @abstractmethod
    def select_action(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """
        Choose one legal action `int8[ACTION_LEN]` for `state` (`int8[STATE_LEN]`).
        Must NOT mutate `state` in place.
        """

    def select_actions_batch(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """
        Choose one legal action per state in `states` (`int8[B, STATE_LEN]`).
        GPU bots override this to evaluate all `B` states in parallel batches.
        """
        n = states.shape[0]
        out = np.empty((n, defs.ACTION_LEN), dtype=np.int8)
        for i in range(n):
            out[i] = self.select_action(states[i], rng)
        return out
