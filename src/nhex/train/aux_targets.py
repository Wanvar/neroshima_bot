"""
nhex.train.aux_targets: Fast Numba helpers for HexHybridNet v3 training-only
auxiliary targets (0.0% inference cost):
  * E1 (Battle-Outcome Aux): immediate `battle.fast_battle` per-hex survival
    (`battle_occ[N, 19]`, `battle_surv[N, 19]`) + HQ damage (`battle_hq_dmg[N, 2]`).
  * E4 (KataGo Short-Term Value): `short_term_v[N]` = root value `t + horizon`
    steps ahead (sign-flipped on player change, or true outcome `z` if game ends).
  * E5 (Opponent Next-Cell Policy): `opp_next_act[N]` in `0..18` (board cell) or
    `19` (Battle/global), with `opp_next_valid[N]` mask.
  * Exact C6 rotational augmentation rotating `states`, `policies`, `legal_masks`,
    `battle_occ`, `battle_surv`, and `opp_next_act` consistently in one pass.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .. import board, defs, tiles
from ..encode import full as encode_full
from ..engine import battle


@njit(cache=True, nogil=True, parallel=True)
def compute_battle_aux_batch(states: np.ndarray):
    """
    Compute immediate hypothetical `battle.fast_battle` survival & HQ damage
    for a batch of states `int8[N, STATE_LEN]`.
    Returns `(occ[N, 19] uint8, surv[N, 19] uint8, hq_dmg[N, 2] float32)`.
    """
    n = states.shape[0]
    occ = np.zeros((n, defs.N_CELLS), dtype=np.uint8)
    surv = np.zeros((n, defs.N_CELLS), dtype=np.uint8)
    hq_dmg = np.zeros((n, 2), dtype=np.float32)

    for i in prange(n):
        st = states[i]
        me = int(st[defs.META_PLAYER])
        cells = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
        hp_before_me = 0
        hp_before_opp = 0

        for c in range(defs.N_CELLS):
            base = defs.BOARD_OFF + c * defs.CELL_BYTES
            t = st[base + defs.COL_TYPE]
            o = st[base + defs.COL_OWNER]
            r = st[base + defs.COL_ROT]
            d = st[base + defs.COL_DMG]
            fl = st[base + defs.COL_FLAGS]
            cells[c, 0] = t
            cells[c, 1] = o
            cells[c, 2] = r
            cells[c, 3] = d
            cells[c, 4] = fl
            if t != defs.T_NONE:
                if tiles.IS_HQ[t]:
                    rem = int(tiles.HP[t]) - int(d)
                    if rem < 0:
                        rem = 0
                    if o == me:
                        hp_before_me = rem
                    else:
                        hp_before_opp = rem
                else:
                    occ[i, c] = 1

        alive = np.empty(defs.N_CELLS, dtype=np.int8)
        dlog = np.empty((0, defs.LOG_COLS), dtype=np.int16)
        battle.fast_battle(cells, alive, dlog, 0)

        hp_after_me = 0
        hp_after_opp = 0
        for c in range(defs.N_CELLS):
            t = cells[c, defs.COL_TYPE]
            if t != defs.T_NONE:
                if tiles.IS_HQ[t]:
                    rem = int(tiles.HP[t]) - int(cells[c, defs.COL_DMG])
                    if rem < 0:
                        rem = 0
                    if cells[c, defs.COL_OWNER] == me:
                        hp_after_me = rem
                    else:
                        hp_after_opp = rem
                elif occ[i, c] == 1:
                    surv[i, c] = 1

        dmg_me = hp_before_me - hp_after_me
        dmg_opp = hp_before_opp - hp_after_opp
        if dmg_me < 0:
            dmg_me = 0
        if dmg_opp < 0:
            dmg_opp = 0
        hq_dmg[i, 0] = float(dmg_me) / 20.0
        hq_dmg[i, 1] = float(dmg_opp) / 20.0

    return occ, surv, hq_dmg


def _action_idx_to_spatial_target(state: np.ndarray, a_idx: int) -> int:
    if a_idx < 0:
        return -2
    if a_idx >= encode_full.POL_PLACE_OFF:
        rem = (a_idx - encode_full.POL_PLACE_OFF) // defs.N_ROTS
        return int(rem % defs.N_CELLS)
    if a_idx >= encode_full.POL_MOVE_OFF:
        return int((a_idx - encode_full.POL_MOVE_OFF) // defs.N_ROTS)
    if a_idx >= encode_full.POL_CELL_OFF:
        return int(a_idx - encode_full.POL_CELL_OFF)
    if a_idx == encode_full.POL_END_IDX:
        return 19
    if a_idx >= encode_full.POL_TOKEN_OFF:
        h = a_idx - encode_full.POL_TOKEN_OFF
        p_idx = int(state[defs.META_PLAYER]) - 1
        t = int(state[defs.PILES_OFF + p_idx * defs.PILE_LEN + int(state[defs.PILE_PTR_OFF + p_idx]) + h])
        if int(tiles.TOKEN_KIND[t]) == defs.ATOK_BATTLE:
            return 19
        return -1  # targeted token -> peek next step for chosen hex
    return -2


def compute_game_st_and_opp(
    game_states: list[np.ndarray],
    game_players: list[int],
    game_root_vals: list[float],
    game_action_idxs: list[int],
    winner: int,
    horizon: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Zero-extra-GPU-cost O(T) computation of E4 (`short_term_v`) and E5
    (`opp_next_act`, `opp_next_valid`) for one completed self-play game.
    """
    n = len(game_states)
    st_v = np.zeros(n, dtype=np.float32)
    opp_act = np.full(n, -1, dtype=np.int16)
    opp_valid = np.zeros(n, dtype=np.uint8)

    # E4: KataGo Short-Term Value (+horizon steps, or terminal z if game ends sooner)
    for i in range(n):
        p_i = game_players[i]
        j = i + horizon
        if j >= n:
            if winner == defs.WINNER_DRAW:
                st_v[i] = 0.0
            elif winner == p_i:
                st_v[i] = 1.0
            else:
                st_v[i] = -1.0
        else:
            sgn = 1.0 if game_players[j] == p_i else -1.0
            st_v[i] = float(np.clip(game_root_vals[j] * sgn, -1.0, 1.0))

    # E5: Opponent's first spatial target in their upcoming STAGE_PLACE turn
    first_tgt = np.full(n, -2, dtype=np.int16)
    for k in range(n):
        if int(game_states[k][defs.META_STAGE]) != defs.STAGE_PLACE:
            continue
        if (
            k > 0
            and game_players[k - 1] == game_players[k]
            and int(game_states[k - 1][defs.META_STAGE]) == defs.STAGE_PLACE
        ):
            continue
        tgt = _action_idx_to_spatial_target(game_states[k], game_action_idxs[k])
        if tgt == -1 and (k + 1) < n:
            a2 = game_action_idxs[k + 1]
            if encode_full.POL_CELL_OFF <= a2 < encode_full.POL_MOVE_OFF:
                tgt = int(a2 - encode_full.POL_CELL_OFF)
            elif encode_full.POL_MOVE_OFF <= a2 < encode_full.POL_PLACE_OFF:
                tgt = int((a2 - encode_full.POL_MOVE_OFF) // defs.N_ROTS)
            else:
                tgt = 19
        if tgt >= 0:
            first_tgt[k] = tgt

    for i in range(n - 1):
        if int(game_states[i][defs.META_STAGE]) != defs.STAGE_PLACE:
            continue
        me = game_players[i]
        lim = min(i + 12, n)
        for j in range(i + 1, lim):
            if game_players[j] != me and first_tgt[j] >= 0:
                opp_act[i] = first_tgt[j]
                opp_valid[i] = 1
                break

    return st_v, opp_act, opp_valid


def compute_game_td_returns(
    game_players: list[int],
    game_root_vals: list[float],
    winner: int,
    td_lambda: float = 0.92,
) -> np.ndarray:
    """
    Backward O(T) TD(lambda) return G_t^{(lambda)} in [-1, 1] from each step's
    acting player perspective, anchored at the true terminal outcome z at T-1.
    """
    n = len(game_players)
    out = np.zeros(n, dtype=np.float32)
    if n == 0:
        return out

    lam = float(np.clip(td_lambda, 0.0, 1.0))
    p_last = game_players[n - 1]
    if winner == defs.WINNER_DRAW:
        g_next = 0.0
    elif winner == p_last:
        g_next = 1.0
    else:
        g_next = -1.0
    out[n - 1] = g_next

    for i in range(n - 2, -1, -1):
        sgn = 1.0 if game_players[i + 1] == game_players[i] else -1.0
        v_next = float(np.clip(game_root_vals[i + 1], -1.0, 1.0)) * sgn
        g_cur = float(np.clip((1.0 - lam) * v_next + lam * (g_next * sgn), -1.0, 1.0))
        out[i] = g_cur
        g_next = g_cur
    return out


@njit(cache=True, nogil=True, parallel=True)
def _augment_batch_c6_aux_jit(
    states,
    policies,
    masks,
    b_occ,
    b_surv,
    opp_act,
    rot_steps,
    out_states,
    out_policies,
    out_masks,
    out_occ,
    out_surv,
    out_opp,
):
    n = states.shape[0]
    for i in prange(n):
        r = int(rot_steps[i])
        encode_full.rotate_state_c6(states[i], r, out_states[i])
        encode_full.rotate_policy_and_mask_c6(states[i], policies[i], masks[i], r, out_policies[i], out_masks[i])
        for c in range(defs.N_CELLS):
            dst_c = int(board.ROT_CELL[r, c])
            out_occ[i, dst_c] = b_occ[i, c]
            out_surv[i, dst_c] = b_surv[i, c]
        oa = int(opp_act[i])
        if 0 <= oa < defs.N_CELLS:
            out_opp[i] = board.ROT_CELL[r, oa]
        else:
            out_opp[i] = oa


def augment_batch_c6_with_aux(
    states: np.ndarray,
    policies: np.ndarray,
    masks: np.ndarray,
    battle_occ: np.ndarray,
    battle_surv: np.ndarray,
    opp_next_act: np.ndarray,
    rng: np.random.Generator,
):
    n = states.shape[0]
    rot_steps = rng.integers(0, defs.N_ROTS, size=n, dtype=np.int8)
    out_s = np.empty_like(states)
    out_p = np.empty_like(policies)
    out_m = np.empty_like(masks)
    out_occ = np.empty_like(battle_occ)
    out_surv = np.empty_like(battle_surv)
    out_opp = np.empty_like(opp_next_act)
    _augment_batch_c6_aux_jit(
        states, policies, masks, battle_occ, battle_surv, opp_next_act, rot_steps,
        out_s, out_p, out_m, out_occ, out_surv, out_opp,
    )
    return out_s, out_p, out_m, out_occ, out_surv, out_opp
