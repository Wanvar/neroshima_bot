"""
nhex.engine.state: flat state initialization and imperfect-information helpers
for Engine v3 (multi-army support: Hegemony & Borgo).

Visibility model:
* Both players see both hands (hand_window) and both armies.
* Only the undrawn portion of a pile (ptr + hand_len .. PILE_LEN) is hidden.
"""
import numpy as np
from numba import njit

from .. import defs
from ..tiles import ARMY_DECK_COUNTS, ARMY_HQ, N_TYPES
from . import rng


@njit(cache=True, nogil=True)
def new_game_armies(state, seed, army_p1: int, army_p2: int):
    for i in range(defs.STATE_LEN):
        state[i] = 0

    s = np.empty(1, dtype=np.uint64)
    rng.init(s, seed)

    # First player: OWNER_P1 or OWNER_P2
    first_p = defs.OWNER_P1 + rng.below(s, defs.N_PLAYERS)
    state[defs.META_PLAYER] = first_p
    state[defs.META_RETURN_PLAYER] = first_p

    state[defs.META_ARMY_P1] = army_p1
    state[defs.META_ARMY_P2] = army_p2

    armies = np.empty(2, dtype=np.int8)
    armies[0] = army_p1
    armies[1] = army_p2

    # Build each player's pile: [Army HQ | shuffled 34-tile army deck]
    for player_idx in range(defs.N_PLAYERS):
        aid = int(armies[player_idx])
        pile_off = defs.PILES_OFF + player_idx * defs.PILE_LEN

        state[pile_off] = ARMY_HQ[aid]
        state[defs.PILE_PTR_OFF + player_idx] = 0
        state[defs.HAND_LEN_OFF + player_idx] = 1

        idx = 1
        for tile_type in range(defs.N_TILE_TYPES):
            count = int(ARMY_DECK_COUNTS[aid, tile_type])
            if count == 0:
                continue
            for _ in range(count):
                state[pile_off + idx] = tile_type
                idx += 1

        assert idx == defs.PILE_LEN
        rng.shuffle(state, pile_off + 1, pile_off + defs.PILE_LEN, s)

    state[defs.META_TURN] = 0
    state[defs.META_PHASE] = defs.PHASE_SETUP
    state[defs.META_FINAL_LEFT] = 0
    state[defs.META_STAGE] = defs.STAGE_PLACE
    state[defs.META_PLACEMENTS_LEFT] = 1
    state[defs.META_DONE] = 0
    state[defs.META_WINNER] = 0
    state[defs.META_ACTIVE_TOKEN] = defs.ATOK_NONE
    state[defs.META_SRC_CELL] = defs.ACT_NONE
    state[defs.META_AUX_CELL] = defs.ACT_NONE
    state[defs.META_BATTLE_INIT] = -1
    state[defs.META_BATTLE_REASON] = defs.BREASON_NONE
    state[defs.META_BATTLE_SUBPHASE] = defs.BSUB_IDLE
    state[defs.META_BATTLE_FLAGS] = 0


@njit(cache=True, nogil=True)
def new_game(state, seed):
    """
    Start a new game with random armies (uniform across all army pairings:
    Heg vs Bor, Bor vs Heg, Heg vs Heg, Bor vs Bor) derived from `seed`.
    """
    s = np.empty(1, dtype=np.uint64)
    rng.init(s, np.uint64(seed) ^ np.uint64(0xA24BAED4963EE407))
    a1 = rng.below(s, defs.N_ARMIES)
    a2 = rng.below(s, defs.N_ARMIES)
    new_game_armies(state, seed, a1, a2)


@njit(cache=True, nogil=True)
def unseen_counts(state, player, out):
    """Count undrawn tiles of `player` (excluding consumed and current hand)."""
    player_idx = player - 1

    for i in range(N_TYPES):
        out[i] = 0

    pile_off = defs.PILES_OFF + player_idx * defs.PILE_LEN
    ptr = state[defs.PILE_PTR_OFF + player_idx]
    hand_len = state[defs.HAND_LEN_OFF + player_idx]

    unseen_start = ptr + hand_len
    for i in range(unseen_start, defs.PILE_LEN):
        out[state[pile_off + i]] += 1


@njit(cache=True, nogil=True)
def determinize_for(state, viewer, seed):
    """Reshuffle only the opponent's undrawn pile (hands are visible)."""
    opponent_idx = (3 - viewer) - 1

    s = np.empty(1, dtype=np.uint64)
    rng.init(s, seed)

    pile_off = defs.PILES_OFF + opponent_idx * defs.PILE_LEN
    ptr = state[defs.PILE_PTR_OFF + opponent_idx]
    hand_len = state[defs.HAND_LEN_OFF + opponent_idx]

    unseen_start = pile_off + ptr + hand_len
    pile_end = pile_off + defs.PILE_LEN
    rng.shuffle(state, unseen_start, pile_end, s)


@njit(cache=True, nogil=True)
def determinize(state, seed):
    determinize_for(state, state[defs.META_PLAYER], seed)


@njit(cache=True, nogil=True)
def randomize_both_undrawn(state, seed: int):
    """Shuffle both players' undrawn piles (hands & board stay untouched)."""
    s = np.empty(1, dtype=np.uint64)
    rng.init(s, np.uint64(seed))
    for p_idx in range(defs.N_PLAYERS):
        pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
        ptr = int(state[defs.PILE_PTR_OFF + p_idx])
        hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
        rng.shuffle(state, pile_off + ptr + hand_len, pile_off + defs.PILE_LEN, s)
