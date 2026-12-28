"""
nhex.encode.v1: legacy 34-dim per-cell board encoding (compatible with Neuromer/MLP/GNN).

Per-cell layout (float32[34]):
  P1 unit occupies slots 0..16, P2 unit occupies slots 17..33, empty cell is all zeros.
  Within the 17-float block:
    0..5  : directional attacks / 3.0
    6..11 : initiative flags for levels 0..5 (0.0 or 1.0)
    12    : owned (1.0)
    13    : player index (0.0 for P1, 1.0 for P2)
    14    : alive (1.0)
    15    : hp / 3.0
    16    : damage_taken / 3.0
"""
import numpy as np
from numba import njit

from .. import defs
from ..tiles import ATTACK_ROT, HP, INIT_MASK

FEATURE_DIM = 34
PLAYER_BLOCK = 17
N_INIT_SLOTS = 6


@njit(cache=True, nogil=True)
def _encode_cells_into(cells_batch, out):
    n = cells_batch.shape[0]
    for i in range(n):
        for c in range(defs.N_CELLS):
            t = cells_batch[i, c, defs.COL_TYPE]
            if t == defs.T_NONE:
                continue
            owner = cells_batch[i, c, defs.COL_OWNER]
            if owner == defs.OWNER_NONE:
                continue

            rot = cells_batch[i, c, defs.COL_ROT]
            dmg = cells_batch[i, c, defs.COL_DMG]
            off = 0 if owner == defs.OWNER_P1 else PLAYER_BLOCK

            for d in range(defs.N_DIRS):
                out[i, c, off + d] = ATTACK_ROT[t, rot, d] / 3.0

            mask = INIT_MASK[t]
            for lvl in range(N_INIT_SLOTS):
                if (mask >> lvl) & 1:
                    out[i, c, off + 6 + lvl] = 1.0

            out[i, c, off + 12] = 1.0
            out[i, c, off + 13] = float(owner - 1)
            out[i, c, off + 14] = 1.0
            out[i, c, off + 15] = HP[t] / 3.0
            out[i, c, off + 16] = dmg / 3.0


def encode_cells(cells_batch: np.ndarray) -> np.ndarray:
    """Encode int8[N, N_CELLS, CELL_BYTES] -> float32[N, N_CELLS, 34]."""
    batch = np.asarray(cells_batch, dtype=np.int8)
    out = np.zeros((batch.shape[0], defs.N_CELLS, FEATURE_DIM), dtype=np.float32)
    _encode_cells_into(batch, out)
    return out


def encode_states(states_batch: np.ndarray) -> np.ndarray:
    """Encode int8[N, STATE_LEN] -> float32[N, N_CELLS, 34]."""
    states = np.asarray(states_batch, dtype=np.int8)
    cells = states[:, defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(
        states.shape[0], defs.N_CELLS, defs.CELL_BYTES
    )
    return encode_cells(cells)
