"""
nhex.game: thin Python facade over the Numba array engine.

Rules of this file
------------------
* No rule logic. Every state transition forwards to a jit function in engine/.
* No duplicated state. Everything exposed is a view or property over self.state.
* Not used in hot self-play / search loops (those call batch/jit functions directly
  on [N, STATE_LEN]). Used by CLI, notebooks, tests, debugging, and inspection.
* Single-action contract: every step applies ONE legal action
  int8[ACTION_LEN] = [kind, hand_idx, cell, rot].
"""
from __future__ import annotations

import numpy as np

from . import defs
from .encode import v1 as encode_v1
from .engine import rules, state as est
from .tiles import ARMY_NAMES, TILE_NAMES
from .tools import render


class IllegalMove(ValueError):
    pass


# --------------------------------------------------------------------------- #
# action constructors (pure numpy, Python side)
# --------------------------------------------------------------------------- #
def make_action(kind: int, hand: int = -1, cell: int = -1, rot: int = -1) -> np.ndarray:
    return np.array([kind, hand, cell, rot], dtype=np.int8)


def discard_action(hand: int) -> np.ndarray:
    return make_action(defs.ACT_DISCARD, hand)


def place_action(hand: int, cell: int, rot: int) -> np.ndarray:
    return make_action(defs.ACT_PLACE, hand, cell, rot)


def token_action(hand: int, cell: int = -1, rot: int = -1) -> np.ndarray:
    return make_action(defs.ACT_TOKEN, hand, cell, rot)


def end_action() -> np.ndarray:
    return make_action(defs.ACT_END)


def cell_action(cell: int) -> np.ndarray:
    return make_action(defs.ACT_SELECT, -1, cell, -1)


def move_action(cell: int, rot: int) -> np.ndarray:
    return make_action(defs.ACT_MOVE, -1, cell, rot)


# --------------------------------------------------------------------------- #
# game facade
# --------------------------------------------------------------------------- #
class Game:
    __slots__ = (
        "state", "seed",
        "_alive", "_prebattle", "_log", "_log_count", "_actions",
    )

    def __init__(
        self,
        seed: int | None = None,
        state: np.ndarray | None = None,
        army_p1: int | None = None,
        army_p2: int | None = None,
    ):
        # Persistent state: one flat int8 row, mutated in place so views stay valid.
        self.state = np.zeros(defs.STATE_LEN, dtype=np.int8)

        # Reusable scratch buffers (allocated once).
        self._alive = np.zeros(defs.N_CELLS, dtype=np.int8)
        self._prebattle = np.zeros((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
        self._log = np.zeros((defs.LOG_CAP, defs.LOG_COLS), dtype=np.int16)
        self._log_count = 0
        self._actions = np.zeros((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)

        if state is not None:
            self.state[:] = state
            self.seed = None
        else:
            self.reset(seed, army_p1=army_p1, army_p2=army_p2)

    # ---- construction ---------------------------------------------------- #
    @classmethod
    def from_state(cls, state: np.ndarray) -> "Game":
        return cls(state=state)

    def copy(self) -> "Game":
        return Game(state=self.state)

    def reset(
        self,
        seed: int | None = None,
        army_p1: int | None = None,
        army_p2: int | None = None,
    ) -> "Game":
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31 - 1))
        self.seed = seed
        if army_p1 is not None and army_p2 is not None:
            est.new_game_armies(self.state, seed, int(army_p1), int(army_p2))
        else:
            est.new_game(self.state, seed)
        self._log_count = 0
        return self

    def determinized(self, seed: int, viewer: int | None = None) -> "Game":
        """Copy with the opponent's undrawn pile reshuffled (hands stay visible)."""
        g = self.copy()
        est.determinize_for(g.state, viewer or self.current_player, seed)
        return g

    # ---- views & properties ---------------------------------------------- #
    @property
    def cells(self) -> np.ndarray:
        a = defs.BOARD_OFF
        return self.state[a: a + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES)

    def hand(self, player: int | None = None) -> np.ndarray:
        """View of `player`'s current hand_window inside their pile."""
        p_idx = (player or self.current_player) - 1
        pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
        ptr = int(self.state[defs.PILE_PTR_OFF + p_idx])
        hand_len = int(self.state[defs.HAND_LEN_OFF + p_idx])
        return self.state[pile_off + ptr: pile_off + ptr + hand_len]

    def hand_names(self, player: int | None = None) -> list[str]:
        return [TILE_NAMES[t] for t in self.hand(player).tolist()]

    def deck_left(self, player: int | None = None) -> int:
        p_idx = (player or self.current_player) - 1
        ptr = int(self.state[defs.PILE_PTR_OFF + p_idx])
        hand_len = int(self.state[defs.HAND_LEN_OFF + p_idx])
        return defs.PILE_LEN - ptr - hand_len

    def hq_hp(self, player: int) -> int:
        return int(rules.hq_hp(self.state, player))

    def army(self, player: int) -> int:
        return int(self.state[defs.META_ARMY_P1 if player == defs.OWNER_P1 else defs.META_ARMY_P2])

    def army_name(self, player: int) -> str:
        return ARMY_NAMES[self.army(player)]

    @property
    def current_player(self) -> int:
        return int(self.state[defs.META_PLAYER])

    @property
    def turn(self) -> int:
        return int(self.state[defs.META_TURN])

    @property
    def phase(self) -> int:
        return int(self.state[defs.META_PHASE])

    @property
    def final_left(self) -> int:
        return int(self.state[defs.META_FINAL_LEFT])

    @property
    def stage(self) -> int:
        return int(self.state[defs.META_STAGE])

    @property
    def placements_left(self) -> int:
        return int(self.state[defs.META_PLACEMENTS_LEFT])

    @property
    def done(self) -> bool:
        return bool(self.state[defs.META_DONE])

    @property
    def winner(self) -> int:
        """0 while running, OWNER_P1 / OWNER_P2, or WINNER_DRAW."""
        return int(self.state[defs.META_WINNER])

    def unseen_counts(self, player: int | None = None) -> np.ndarray:
        """Undrawn tiles of `player` (draw pile only; hands are visible), per type id."""
        out = np.zeros(defs.N_TILE_TYPES, dtype=np.int8)
        est.unseen_counts(self.state, player or self.current_player, out)
        return out

    # ---- actions --------------------------------------------------------- #
    def legal_actions(self) -> np.ndarray:
        """
        int8[count, ACTION_LEN] for the current state. Returns a view over an
        internal buffer (overwritten on the next call; .copy() if you keep it).
        """
        n = rules.legal_actions(self.state, self._actions)
        if n < 0:
            raise OverflowError("legal_actions buffer too small")
        return self._actions[:n]

    def check_action(self, action: np.ndarray) -> str | None:
        """None if legal, otherwise a human-readable error message."""
        code = int(rules.check_action(self.state, action))
        return None if code == rules.ERR_OK else rules.ERRORS[code]

    def random_action(self, rng: np.random.Generator) -> np.ndarray:
        acts = self.legal_actions()
        if len(acts) == 0:
            raise IllegalMove("no legal actions available")
        return acts[int(rng.integers(len(acts)))].copy()

    def step(self, action: np.ndarray, validate: bool = True) -> bool:
        """Apply one legal action in place. Returns `done`."""
        if self.done:
            raise IllegalMove("game is over")
        act = np.asarray(action, dtype=np.int8)
        if validate:
            err = self.check_action(act)
            if err is not None:
                raise IllegalMove(err)
        self._log_count = int(
            rules.step_action(self.state, act, self._alive, self._prebattle, self._log, 0)
        )
        return self.done

    # Backwards-compatible alias for callers expecting `step_action`
    step_action = step

    # ---- encoding -------------------------------------------------------- #
    def encode_v1(self) -> np.ndarray:
        """Legacy 34-dim board encoding, float32[N_CELLS, 34]."""
        return encode_v1.encode_cells(self.cells[None])[0]

    # ---- display (cold path) --------------------------------------------- #
    def battle_log(self) -> str:
        return render.format_log(self._log, self._log_count)

    def render(self, show_last_battle: bool = False, use_color: bool = True) -> str:
        if show_last_battle and self._log_count > 0:
            return render.render_board(
                self.cells, self._prebattle, self._log, self._log_count, use_color=use_color
            )
        return render.render_board(self.cells, use_color=use_color)

    def render_hand(self, player: int | None = None) -> str:
        return render.render_hand(self.hand_names(player))

    def format_action(self, action: np.ndarray) -> str:
        return render.format_action(action, self.hand_names(self.current_player))

    def __str__(self) -> str:
        return self.render()

    def __repr__(self) -> str:
        return (
            f"Game(seed={self.seed}, turn={self.turn}, player={self.current_player}, "
            f"phase={self.phase}, stage={self.stage}, done={self.done}, winner={self.winner})"
        )


# --------------------------------------------------------------------------- #
# smoke test: random game played one action at a time
# --------------------------------------------------------------------------- #
def random_game(seed: int, max_actions: int = 1000) -> Game:
    rng = np.random.default_rng(seed)
    g = Game(seed)
    for _ in range(max_actions):
        if g.done:
            break
        g.step(g.random_action(rng))
    return g


if __name__ == "__main__":
    g = random_game(1)
    print(repr(g))
    print(f"HQ HP: P1={g.hq_hp(defs.OWNER_P1)}, P2={g.hq_hp(defs.OWNER_P2)}")
    print(g.render(show_last_battle=True))
