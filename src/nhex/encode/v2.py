"""
nhex.encode.v2: clean per-cell board encoding for Transformer / GNN / MLP models.

Per-cell layout (float32[30]):
  0..7   : multi-hot initiative encoding for levels 0..MAX_INITIATIVE (8 floats)
           e.g. initiatives [2, 3] -> [0, 0, 1, 1, 0, 0, 0, 0]
  8..13  : directional melee attacks    ATTACK_ROT[t, rot, 0..5]   / MAX_ATTACK (6 floats)
  14..19 : directional ranged attacks   RANGED_ROT[t, rot, 0..5]   / MAX_ATTACK (6 floats)
  20..25 : directional piercing attacks PIERCING_ROT[t, rot, 0..5] / MAX_ATTACK (6 floats)
  26..27 : owner one-hot [is_p1, is_p2] (empty cell -> [0, 0])
  28     : hp / hp_scale
  29     : dmg / hp_scale
"""
import numpy as np
from numba import njit, prange

from .. import defs
from ..tiles import ATTACK_ROT, HP, INIT_MASK, PIERCING_ROT, RANGED_ROT, UNIT_TYPES

N_INIT_SLOTS = defs.MAX_INITIATIVE + 1
MAX_ATTACK = float(max(int(ATTACK_ROT.max()), int(RANGED_ROT.max()), int(PIERCING_ROT.max())))
MAX_UNIT_HP = float(HP[UNIT_TYPES].max())

INIT_OFF = 0
MELEE_OFF = INIT_OFF + N_INIT_SLOTS
RANGED_OFF = MELEE_OFF + defs.ATTACKS_LEN
PIERCING_OFF = RANGED_OFF + defs.ATTACKS_LEN
OWNER_OFF = PIERCING_OFF + defs.ATTACKS_LEN
HP_OFF = OWNER_OFF + 2
DMG_OFF = HP_OFF + 1
FEATURE_DIM = DMG_OFF + 1

# Backwards-compatible alias
ATK_OFF = MELEE_OFF

assert FEATURE_DIM == 30


@njit(cache=True, nogil=True)
def encode_single_board(cells, out_board, hp_scale=MAX_UNIT_HP):
    """Encode one board `cells` (int8[N_CELLS, CELL_BYTES]) into `out_board` (float32[N_CELLS, 30])."""
    for c in range(defs.N_CELLS):
        for f in range(FEATURE_DIM):
            out_board[c, f] = 0.0

        t = cells[c, defs.COL_TYPE]
        if t == defs.T_NONE:
            continue
        owner = cells[c, defs.COL_OWNER]
        if owner == defs.OWNER_NONE:
            continue

        rot = cells[c, defs.COL_ROT]
        dmg = cells[c, defs.COL_DMG]

        mask = INIT_MASK[t]
        for lvl in range(N_INIT_SLOTS):
            if (mask >> lvl) & 1:
                out_board[c, INIT_OFF + lvl] = 1.0

        for d in range(defs.ATTACKS_LEN):
            out_board[c, MELEE_OFF + d] = ATTACK_ROT[t, rot, d] / MAX_ATTACK
            out_board[c, RANGED_OFF + d] = RANGED_ROT[t, rot, d] / MAX_ATTACK
            out_board[c, PIERCING_OFF + d] = PIERCING_ROT[t, rot, d] / MAX_ATTACK

        if owner == defs.OWNER_P1:
            out_board[c, OWNER_OFF] = 1.0
        else:
            out_board[c, OWNER_OFF + 1] = 1.0

        out_board[c, HP_OFF] = HP[t] / hp_scale
        out_board[c, DMG_OFF] = dmg / hp_scale


@njit(cache=True, nogil=True, parallel=True)
def encode_cells_into(cells_batch, out, hp_scale=MAX_UNIT_HP):
    n = cells_batch.shape[0]
    for i in prange(n):
        encode_single_board(cells_batch[i], out[i], hp_scale)


def encode_cells(
    cells_batch: np.ndarray,
    hp_scale: float = MAX_UNIT_HP,
    flat: bool = False,
) -> np.ndarray:
    """Encode int8[N, N_CELLS, CELL_BYTES] -> float32[N, N_CELLS, 30] (or [N, 570] if flat=True)."""
    batch = np.asarray(cells_batch, dtype=np.int8)
    out = np.empty((batch.shape[0], defs.N_CELLS, FEATURE_DIM), dtype=np.float32)
    encode_cells_into(batch, out, float(hp_scale))
    return out.reshape(batch.shape[0], -1) if flat else out


def encode_states(
    states_batch: np.ndarray,
    hp_scale: float = MAX_UNIT_HP,
    flat: bool = False,
) -> np.ndarray:
    """Encode int8[N, STATE_LEN] -> float32[N, N_CELLS, 30] (or [N, 570] if flat=True)."""
    states = np.asarray(states_batch, dtype=np.int8)
    cells = states[:, defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(
        states.shape[0], defs.N_CELLS, defs.CELL_BYTES
    )
    return encode_cells(cells, hp_scale=hp_scale, flat=flat)
