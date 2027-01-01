"""
nhex.encode.full: Engine v3 canonical full-state encoder, action<->policy mapping,
and exact C6 rotational augmentation (supporting Hegemony, Borgo & future armies).

Canonical perspective (`me = state[META_PLAYER]`, `opp = 3 - me`):
  * board_feats    : float32[N, 19, 74]  (effective attacks/init + signed buff deltas + flags)
  * my_hand_feats  : float32[N, 3, 74]
  * my_hand_mask   : bool[N, 3]
  * opp_hand_feats : float32[N, 3, 74]
  * opp_hand_mask  : bool[N, 3]
  * deck_stats     : float32[N, 2, K, 3] (K = drawable tile types across all armies)
  * global_feats   : float32[N, 34]

Policy space (POLICY_SIZE = 482):
  * 0..2     : ACT_DISCARD(hand_idx)
  * 3..5     : ACT_TOKEN(hand_idx)
  * 6        : ACT_END
  * 7..25    : ACT_CELL(cell)                 (board move / target / src / push / medic)
  * 26..139  : ACT_MOVE(cell, rot)            (move dst+rot OR QM unit+dir)
  * 140..481 : ACT_PLACE(hand_idx, cell, rot)
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit, prange

from .. import board, defs
from ..engine import battle, rules
from ..tiles import (
    ATTACK_ROT,
    CAT_HQ,
    CAT_MODULE,
    CAT_UNIT,
    CATEGORY,
    DRAWABLE_ANY,
    HAS_ENEMY_INIT,
    HAS_EXTRA_ACT,
    HAS_MEDIC,
    HAS_MELEE,
    HAS_MOD_INIT,
    HAS_MOD_MELEE,
    HAS_MOD_RANGED,
    HAS_NET,
    HAS_PIERCING,
    HAS_QM,
    HAS_RANGED,
    HAS_SCOPER,
    HAS_TRANSPORT,
    HP,
    INIT_MASK,
    IS_CLOWN,
    IS_HQ,
    IS_MOBILE,
    IS_RECON,
    MOD_ENEMY_INIT_ROT,
    MOD_EXTRA_ACT_ROT,
    MOD_INIT_ROT,
    MOD_MEDIC_ROT,
    MOD_MELEE_ROT,
    MOD_QM_ROT,
    MOD_RANGED_ROT,
    MOD_SCOPER_ROT,
    MOD_TRANSPORT_ROT,
    N_TYPES,
    NET_ROT,
    PIERCING_ROT,
    RANGED_ROT,
    ROT_PERIOD,
    SHIELD_ROT,
    TOKEN_KIND,
    UNIT_TYPES,
)

# --------------------------------------------------------------------------- #
# Policy index layout (482 fixed canonical slots)
# --------------------------------------------------------------------------- #
POL_DISCARD_OFF = 0
POL_TOKEN_OFF = POL_DISCARD_OFF + defs.HAND_SIZE                    # 3
POL_END_IDX = POL_TOKEN_OFF + defs.HAND_SIZE                        # 6
POL_CELL_OFF = POL_END_IDX + 1                                      # 7
POL_MOVE_OFF = POL_CELL_OFF + defs.N_CELLS                          # 26
POL_PLACE_OFF = POL_MOVE_OFF + defs.N_CELLS * defs.N_ROTS           # 140
POLICY_SIZE = POL_PLACE_OFF + defs.HAND_SIZE * defs.N_CELLS * defs.N_ROTS  # 482

assert POLICY_SIZE == 482

# --------------------------------------------------------------------------- #
# Shared tile feature schema (74 floats per tile)
# --------------------------------------------------------------------------- #
N_INIT_SLOTS = defs.MAX_INITIATIVE + 1   # 8
ATK_NORM = 4.0                           # keeps strong resolution for typical 1..4 attacks
BUFF_NORM = 3.0
MAX_UNIT_HP = float(max(3, int(HP[UNIT_TYPES].max())))
HQ_MAX_HP = 20.0

TF_INIT_OFF = 0                          # 8:  0..7   (effective initiative levels)
TF_MELEE_OFF = TF_INIT_OFF + N_INIT_SLOTS          # 6:  8..13  (effective melee / 4)
TF_RANGED_OFF = TF_MELEE_OFF + defs.ATTACKS_LEN    # 6: 14..19  (effective ranged / 4)
TF_PIERCING_OFF = TF_RANGED_OFF + defs.ATTACKS_LEN # 6: 20..25  (effective piercing / 4)
TF_NET_OFF = TF_PIERCING_OFF + defs.ATTACKS_LEN    # 6: 26..31  (directional net)
TF_SHIELD_OFF = TF_NET_OFF + defs.ATTACKS_LEN      # 6: 32..37  (directional shield)
TF_MOD_CONN_OFF = TF_SHIELD_OFF + defs.ATTACKS_LEN # 6: 38..43  (module/HQ connection dirs)
TF_MOD_TYPE_OFF = TF_MOD_CONN_OFF + defs.N_DIRS    # 10: 44..53 [melee, ranged, init, tr, med, qm, extra_act, enemy_init, recon, scoper]
TF_OWNER_OFF = TF_MOD_TYPE_OFF + 10                # 2:  54..55 [is_me, is_opp]
TF_CAT_OFF = TF_OWNER_OFF + 2                      # 3:  56..58 [is_hq, is_unit, is_module]
TF_TOK_OFF = TF_CAT_OFF + 3                        # 6:  59..64 [battle, move, sniper, push, grenade, bomb]
TF_UNIT_HP = TF_TOK_OFF + 6                        # 1:  65
TF_DMG_NORM = TF_UNIT_HP + 1                       # 1:  66
TF_REM_RATIO = TF_DMG_NORM + 1                     # 1:  67
TF_PENDING_DMG = TF_REM_RATIO + 1                  # 1:  68
TF_BUFF_MELEE = TF_PENDING_DMG + 1                 # 1:  69     (signed buff_melee / 3)
TF_BUFF_RANGED = TF_BUFF_MELEE + 1                 # 1:  70     (signed buff_ranged / 3)
TF_BUFF_INIT = TF_BUFF_RANGED + 1                  # 1:  71     (signed buff_init / 3, neg for Saboteur)
TF_IS_NETTED = TF_BUFF_INIT + 1                    # 1:  72
TF_IS_MOBILE = TF_IS_NETTED + 1                    # 1:  73
TF_AVAIL_TR = TF_IS_MOBILE + 1                     # 1:  74
TF_AVAIL_MOB = TF_AVAIL_TR + 1                     # 1:  75
TF_HAS_MEDIC = TF_AVAIL_MOB + 1                    # 1:  76
TF_HAS_QM = TF_HAS_MEDIC + 1                       # 1:  77
TF_HAS_EXTRA_ACT = TF_HAS_QM + 1                   # 1:  78     (Mother / Outpost HQ extra attack active)
TF_IS_CLOWN = TF_HAS_EXTRA_ACT + 1                 # 1:  79     (Moloch Clown explosion capability)
TF_IS_HIJACKED = TF_IS_CLOWN + 1                   # 1:  80     (Module hijacked by enemy Outpost Scoper)
TF_IS_SELECTED = TF_IS_HIJACKED + 1                # 1:  81
TILE_FEAT_DIM = TF_IS_SELECTED + 1                 # 82

assert TILE_FEAT_DIM == 82

# --------------------------------------------------------------------------- #
# Global feature schema (47 floats)
# --------------------------------------------------------------------------- #
GLOBAL_FEAT_DIM = 4 + defs.N_STAGES + defs.N_ATOKS + 11 + 2 * defs.N_ARMIES + 2  # 47
assert GLOBAL_FEAT_DIM == 47
DECK_STAT_DIM = 3  # [count_norm, p_single, p_next_draw]

# --------------------------------------------------------------------------- #
# v4 Board-only & Global Tactical Input Planes (opt-in via include_v4=True;
# preserves TILE_FEAT_DIM=82 & GLOBAL_FEAT_DIM=47 for v1/v2/v3 zero-overhead!)
# --------------------------------------------------------------------------- #
BT_IS_EMPTY = 0              # 1.0 if cell is empty else 0.0
BT_AURA_MY_MELEE = 1         # incoming friendly/hijacked +melee aura / 3
BT_AURA_MY_RANGED = 2        # incoming friendly/hijacked +ranged aura / 3
BT_AURA_MY_INIT = 3          # incoming friendly/hijacked +init aura / 3
BT_AURA_MY_MEDIC = 4         # adjacent active friendly/hijacked Medic points here
BT_AURA_MY_TRANSPORT = 5     # adjacent active friendly/hijacked Transport points here
BT_AURA_MY_QM = 6            # adjacent active friendly/hijacked Quartermaster points here
BT_AURA_MY_EXTRA_ACT = 7     # incoming friendly/hijacked Mother / Outpost HQ extra action
BT_HAZARD_OPP_NET = 8        # un-netted enemy Net points at this hex
BT_HAZARD_OPP_SABOTEUR = 9   # un-netted enemy Saboteur -init / 2
BT_HAZARD_OPP_SCOPER = 10    # un-netted enemy Scoper points at this hex
BT_THREAT_OPP_MELEE = 11     # total incoming enemy melee dmg (eff * n_acts) / 4
BT_THREAT_OPP_RANGED = 12    # total incoming enemy ranged dmg along unobstructed LOS / 4
BT_THREAT_OPP_GAUSS = 13     # total incoming enemy Gauss piercing dmg / 4
BT_THREAT_OPP_MAX_INIT = 14  # max initiative of enemy attacks hitting this hex / 8
BT_THREAT_MY_MELEE = 15      # total incoming MY melee dmg (eff * n_acts) / 4
BT_THREAT_MY_RANGED = 16     # total incoming MY ranged dmg along unobstructed LOS / 4
BT_THREAT_MY_GAUSS = 17      # total incoming MY Gauss piercing dmg / 4
BT_AURA_MY_NET = 18          # un-netted MY Net points at this hex
BT_BLOCK_OPP_TO_MY_HQ = 19   # empty-hex bodyguard: enemy ranged dmg to MY HQ blocked here / 4
BT_BLOCK_MY_TO_OPP_HQ = 20   # empty-hex LOS: MY ranged dmg to OPP HQ passing through here / 4
BT_SIM_SURVIVES = 21         # exact immediate fast_battle: 1.0 if occupied tile survives
BT_SIM_DMG_TAKEN = 22        # exact immediate fast_battle: normalized dmg taken (1.0 if killed)
BT_SIM_REM_HP_RATIO = 23     # exact immediate fast_battle: post-battle rem_hp / max_hp
BOARD_TACTICAL_DIM = 24
assert BOARD_TACTICAL_DIM == 24

GT_SIM_HQ_DMG_ME = 0         # immediate fast_battle dmg to MY HQ / 20
GT_SIM_HQ_DMG_OPP = 1        # immediate fast_battle dmg to OPP HQ / 20
GT_SIM_HQ_DMG_DIFF = 2       # (dmg_opp - dmg_me) / 20
GT_SIM_MY_HQ_REM = 3         # post-battle MY effective HQ HP / 20
GT_SIM_OPP_HQ_REM = 4        # post-battle OPP effective HQ HP / 20
GT_SIM_LETHAL_OPP = 5        # 1.0 if immediate battle destroys OPP HQ
GT_SIM_LETHAL_ME = 6         # 1.0 if immediate battle destroys MY HQ
GT_SIM_UNIT_DIFF = 7         # clamped (surviving my non-HQ - opp non-HQ) / 10
GLOBAL_TACTICAL_DIM = 8
assert GLOBAL_TACTICAL_DIM == 8

# Union of all drawable tile types across all armies (used by DeckSetEncoder)
DECK_TILE_TYPES = np.flatnonzero(DRAWABLE_ANY > 0).astype(np.int8)
DECK_TILE_TYPES.setflags(write=False)
N_DECK_TYPES = len(DECK_TILE_TYPES)


# Precomputed module-connection direction mask [N_TYPES, N_ROTS, N_DIRS]
def _build_mod_conn_rot() -> np.ndarray:
    arr = (
        (MOD_MELEE_ROT > 0)
        | (MOD_RANGED_ROT > 0)
        | (MOD_INIT_ROT > 0)
        | (MOD_TRANSPORT_ROT > 0)
        | (MOD_MEDIC_ROT > 0)
        | (MOD_QM_ROT > 0)
        | (MOD_EXTRA_ACT_ROT > 0)
        | (MOD_ENEMY_INIT_ROT > 0)
        | (MOD_SCOPER_ROT > 0)
    ).astype(np.int8)
    arr.flags.writeable = False
    return arr


MOD_CONN_ROT = _build_mod_conn_rot()


def build_deck_tile_base_feats(owner_slot: int) -> np.ndarray:
    """
    Build static float32[N_DECK_TYPES, TILE_FEAT_DIM] features for every drawable
    tile type (at rot=0, dmg=0, unbuffed), setting owner channel `owner_slot` (0=me, 1=opp).
    """
    feats = np.zeros((N_DECK_TYPES, TILE_FEAT_DIM), dtype=np.float32)
    for k, t in enumerate(DECK_TILE_TYPES.tolist()):
        _write_tile_feat(
            feats[k], t, 0, 0, 0, owner_slot,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    return feats


class EncodedBatch(NamedTuple):
    board_feats: np.ndarray      # float32[N, 19, 82]
    my_hand_feats: np.ndarray    # float32[N, 3, 82]
    my_hand_mask: np.ndarray     # bool[N, 3]
    opp_hand_feats: np.ndarray   # float32[N, 3, 82]
    opp_hand_mask: np.ndarray    # bool[N, 3]
    deck_stats: np.ndarray       # float32[N, 2, N_DECK_TYPES, 3]
    global_feats: np.ndarray     # float32[N, 47]
    board_tactical: np.ndarray | None = None   # v4 only: float32[N, 19, 24]
    global_tactical: np.ndarray | None = None  # v4 only: float32[N, 8]


# --------------------------------------------------------------------------- #
# Action <-> policy index conversion (Numba)
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def action_to_policy_idx(action) -> int:
    kind = int(action[defs.ACT_KIND])
    if kind == defs.ACT_DISCARD:
        return POL_DISCARD_OFF + int(action[defs.ACT_HAND])
    if kind == defs.ACT_TOKEN:
        return POL_TOKEN_OFF + int(action[defs.ACT_HAND])
    if kind == defs.ACT_END:
        return POL_END_IDX
    if kind == defs.ACT_SELECT:
        return POL_CELL_OFF + int(action[defs.ACT_CELL])
    if kind == defs.ACT_MOVE:
        c = int(action[defs.ACT_CELL])
        r = int(action[defs.ACT_ROT])
        return POL_MOVE_OFF + c * defs.N_ROTS + r
    if kind == defs.ACT_PLACE:
        h = int(action[defs.ACT_HAND])
        c = int(action[defs.ACT_CELL])
        r = int(action[defs.ACT_ROT])
        return POL_PLACE_OFF + (h * defs.N_CELLS + c) * defs.N_ROTS + r
    return -1


@njit(cache=True, nogil=True)
def policy_idx_to_action(idx: int, out_action) -> None:
    if idx < POL_TOKEN_OFF:
        out_action[defs.ACT_KIND] = defs.ACT_DISCARD
        out_action[defs.ACT_HAND] = idx - POL_DISCARD_OFF
        out_action[defs.ACT_CELL] = defs.ACT_NONE
        out_action[defs.ACT_ROT] = defs.ACT_NONE
    elif idx < POL_END_IDX:
        out_action[defs.ACT_KIND] = defs.ACT_TOKEN
        out_action[defs.ACT_HAND] = idx - POL_TOKEN_OFF
        out_action[defs.ACT_CELL] = defs.ACT_NONE
        out_action[defs.ACT_ROT] = defs.ACT_NONE
    elif idx == POL_END_IDX:
        out_action[defs.ACT_KIND] = defs.ACT_END
        out_action[defs.ACT_HAND] = defs.ACT_NONE
        out_action[defs.ACT_CELL] = defs.ACT_NONE
        out_action[defs.ACT_ROT] = defs.ACT_NONE
    elif idx < POL_MOVE_OFF:
        out_action[defs.ACT_KIND] = defs.ACT_SELECT
        out_action[defs.ACT_HAND] = defs.ACT_NONE
        out_action[defs.ACT_CELL] = idx - POL_CELL_OFF
        out_action[defs.ACT_ROT] = defs.ACT_NONE
    elif idx < POL_PLACE_OFF:
        rem = idx - POL_MOVE_OFF
        r = rem % defs.N_ROTS
        c = rem // defs.N_ROTS
        out_action[defs.ACT_KIND] = defs.ACT_MOVE
        out_action[defs.ACT_HAND] = defs.ACT_NONE
        out_action[defs.ACT_CELL] = c
        out_action[defs.ACT_ROT] = r
    else:
        rem = idx - POL_PLACE_OFF
        r = rem % defs.N_ROTS
        rem //= defs.N_ROTS
        c = rem % defs.N_CELLS
        h = rem // defs.N_CELLS
        out_action[defs.ACT_KIND] = defs.ACT_PLACE
        out_action[defs.ACT_HAND] = h
        out_action[defs.ACT_CELL] = c
        out_action[defs.ACT_ROT] = r


@njit(cache=True, nogil=True)
def legal_policy_mask(state, actions_buf, mask_out) -> int:
    for i in range(POLICY_SIZE):
        mask_out[i] = False
    n = rules.legal_actions(state, actions_buf)
    if n <= 0:
        return n
    for k in range(n):
        idx = action_to_policy_idx(actions_buf[k])
        if 0 <= idx < POLICY_SIZE:
            mask_out[idx] = True
    return n


def legal_policy_masks_batch(states_batch: np.ndarray) -> np.ndarray:
    states = np.asarray(states_batch, dtype=np.int8)
    n = states.shape[0]
    masks = np.zeros((n, POLICY_SIZE), dtype=np.bool_)
    _legal_masks_batch_jit(states, masks)
    return masks


@njit(cache=True, nogil=True, parallel=True)
def _legal_masks_batch_jit(states, masks_out):
    n = states.shape[0]
    for i in prange(n):
        actions_buf = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
        legal_policy_mask(states[i], actions_buf, masks_out[i])


# --------------------------------------------------------------------------- #
# Full-state Numba encoder
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _write_tile_feat(
    out_row,
    tile_type: int,
    rot: int,
    dmg: int,
    pending_dmg: int,
    owner_slot: int,
    buff_m: int,
    buff_r: int,
    buff_i: int,
    is_netted: int,
    avail_tr: int,
    avail_mob: int,
    has_med: int,
    has_qm: int,
    extra_act: int,
    is_hijacked: int,
    is_selected: int,
):
    for f in range(TILE_FEAT_DIM):
        out_row[f] = 0.0
    if tile_type == defs.T_NONE:
        return

    # 1. Effective initiative levels (shifted by buff_i + Mother extra_act; NOT zeroed by net!)
    emask = battle.eff_init_mask(tile_type, buff_i, extra_act)
    for lvl in range(N_INIT_SLOTS):
        if (emask >> lvl) & 1:
            out_row[TF_INIT_OFF + lvl] = 1.0

    # 2. Effective directional attacks (base + buff where base > 0; Gauss ignores buff_r; NOT zeroed by net!)
    for d in range(defs.ATTACKS_LEN):
        bm = int(ATTACK_ROT[tile_type, rot, d])
        if bm > 0:
            v = bm + buff_m
            if v < 0:
                v = 0
            out_row[TF_MELEE_OFF + d] = float(v) / ATK_NORM

        br = int(RANGED_ROT[tile_type, rot, d])
        if br > 0:
            v = br + buff_r
            if v < 0:
                v = 0
            out_row[TF_RANGED_OFF + d] = float(v) / ATK_NORM

        bp = int(PIERCING_ROT[tile_type, rot, d])
        if bp > 0:
            out_row[TF_PIERCING_OFF + d] = float(bp) / ATK_NORM

        if NET_ROT[tile_type, rot, d] > 0:
            out_row[TF_NET_OFF + d] = 1.0
        if SHIELD_ROT[tile_type, rot, d] > 0:
            out_row[TF_SHIELD_OFF + d] = 1.0
        if MOD_CONN_ROT[tile_type, rot, d] > 0:
            out_row[TF_MOD_CONN_OFF + d] = 1.0

    # 3. Module capability flags (10 types)
    if HAS_MOD_MELEE[tile_type]:
        out_row[TF_MOD_TYPE_OFF + 0] = 1.0
    if HAS_MOD_RANGED[tile_type]:
        out_row[TF_MOD_TYPE_OFF + 1] = 1.0
    if HAS_MOD_INIT[tile_type]:
        out_row[TF_MOD_TYPE_OFF + 2] = 1.0
    if HAS_TRANSPORT[tile_type]:
        out_row[TF_MOD_TYPE_OFF + 3] = 1.0
    if HAS_MEDIC[tile_type]:
        out_row[TF_MOD_TYPE_OFF + 4] = 1.0
    if HAS_QM[tile_type]:
        out_row[TF_MOD_TYPE_OFF + 5] = 1.0
    if HAS_EXTRA_ACT[tile_type]:
        out_row[TF_MOD_TYPE_OFF + 6] = 1.0
    if HAS_ENEMY_INIT[tile_type]:
        out_row[TF_MOD_TYPE_OFF + 7] = 1.0
    if IS_RECON[tile_type]:
        out_row[TF_MOD_TYPE_OFF + 8] = 1.0
    if HAS_SCOPER[tile_type]:
        out_row[TF_MOD_TYPE_OFF + 9] = 1.0

    # 4. Owner & category
    out_row[TF_OWNER_OFF + owner_slot] = 1.0
    cat = int(CATEGORY[tile_type])
    is_hq = cat == CAT_HQ
    if is_hq:
        out_row[TF_CAT_OFF + 0] = 1.0
    elif cat == CAT_UNIT:
        out_row[TF_CAT_OFF + 1] = 1.0
    elif cat == CAT_MODULE:
        out_row[TF_CAT_OFF + 2] = 1.0

    # 5. Instant action token one-hot (battle, move, sniper, push, grenade, bomb)
    tk = int(TOKEN_KIND[tile_type])
    if 1 <= tk <= 5:
        out_row[TF_TOK_OFF + (tk - 1)] = 1.0
    elif tk == defs.ATOK_BOMB:
        out_row[TF_TOK_OFF + 5] = 1.0

    # 6. HP, damage & pending battle damage
    hp = float(HP[tile_type])
    if hp > 0.0:
        unit_hp = hp if hp < MAX_UNIT_HP else MAX_UNIT_HP
        out_row[TF_UNIT_HP] = unit_hp / MAX_UNIT_HP
        dmg_scale = HQ_MAX_HP if is_hq else MAX_UNIT_HP
        out_row[TF_DMG_NORM] = float(dmg) / dmg_scale
        out_row[TF_PENDING_DMG] = float(pending_dmg) / dmg_scale
        rem = hp - float(dmg)
        if rem < 0.0:
            rem = 0.0
        out_row[TF_REM_RATIO] = rem / hp

    # 7. Signed buff deltas & dynamic board flags
    out_row[TF_BUFF_MELEE] = float(buff_m) / BUFF_NORM
    out_row[TF_BUFF_RANGED] = float(buff_r) / BUFF_NORM
    out_row[TF_BUFF_INIT] = float(buff_i) / BUFF_NORM
    if is_netted != 0:
        out_row[TF_IS_NETTED] = 1.0
    if IS_MOBILE[tile_type]:
        out_row[TF_IS_MOBILE] = 1.0
    if avail_tr != 0:
        out_row[TF_AVAIL_TR] = 1.0
    if avail_mob != 0:
        out_row[TF_AVAIL_MOB] = 1.0
    if has_med != 0:
        out_row[TF_HAS_MEDIC] = 1.0
    if has_qm != 0:
        out_row[TF_HAS_QM] = 1.0
    if extra_act > 0:
        out_row[TF_HAS_EXTRA_ACT] = 1.0
    if IS_CLOWN[tile_type]:
        out_row[TF_IS_CLOWN] = 1.0
    if is_hijacked != 0:
        out_row[TF_IS_HIJACKED] = 1.0
    if is_selected != 0:
        out_row[TF_IS_SELECTED] = 1.0


@njit(cache=True, nogil=True)
def _hypergeom_at_least_one(total_n: int, copies_c: int, draw_k: int) -> float:
    if total_n <= 0 or copies_c <= 0 or draw_k <= 0:
        return 0.0
    if copies_c > total_n - draw_k:
        return 1.0
    p_none = 1.0
    for j in range(draw_k):
        p_none *= float(total_n - copies_c - j) / float(total_n - j)
    res = 1.0 - p_none
    if res < 0.0:
        return 0.0
    if res > 1.0:
        return 1.0
    return res


@njit(cache=True, nogil=True)
def _fill_deck_stats(state, player: int, out_deck_stats) -> int:
    p_idx = player - 1
    pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
    ptr = int(state[defs.PILE_PTR_OFF + p_idx])
    hand_len = int(state[defs.HAND_LEN_OFF + p_idx])

    unseen_start = ptr + hand_len
    deck_left = defs.PILE_LEN - unseen_start

    counts = np.zeros(N_TYPES, dtype=np.int16)
    for pos in range(unseen_start, defs.PILE_LEN):
        counts[state[pile_off + pos]] += 1

    draw_need = defs.HAND_SIZE - hand_len
    if draw_need < 1:
        draw_need = 1
    draw_k = draw_need if draw_need < deck_left else deck_left

    inv_deck_len = 1.0 / float(defs.DECK_LEN)
    inv_left = 1.0 / float(deck_left) if deck_left > 0 else 0.0

    for k in range(N_DECK_TYPES):
        t = DECK_TILE_TYPES[k]
        c = int(counts[t])
        out_deck_stats[k, 0] = float(c) * inv_deck_len
        out_deck_stats[k, 1] = float(c) * inv_left
        out_deck_stats[k, 2] = _hypergeom_at_least_one(deck_left, c, draw_k)

    return deck_left


@njit(cache=True, nogil=True)
def _effective_hq_hp(state, player: int) -> float:
    hp = rules.hq_hp(state, player)
    if hp > 0:
        return float(hp)
    if rules._has_hq_in_hand(state, player):
        return HQ_MAX_HP
    return 0.0


@njit(cache=True, nogil=True)
def encode_single_state(
    state,
    board_out,
    my_hand_out,
    my_hand_mask_out,
    opp_hand_out,
    opp_hand_mask_out,
    deck_stats_out,
    global_out,
):
    me = int(state[defs.META_PLAYER])
    opp = 3 - me

    cells = state[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES)
    pending = state[defs.PENDING_DMG_OFF: defs.PENDING_DMG_OFF + defs.PENDING_DMG_LEN]

    is_netted = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_m = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_r = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_i = np.empty(defs.N_CELLS, dtype=np.int8)
    has_tr = np.empty(defs.N_CELLS, dtype=np.int8)
    has_med = np.empty(defs.N_CELLS, dtype=np.int8)
    has_qm = np.empty(defs.N_CELLS, dtype=np.int8)
    extra_act = np.empty(defs.N_CELLS, dtype=np.int8)
    mod_own = np.empty(defs.N_CELLS, dtype=np.int8)
    has_recon = np.empty(3, dtype=np.int8)
    battle.compute_board_modifiers(
        cells, is_netted, buff_m, buff_r, buff_i, has_tr, has_med, has_qm, extra_act, mod_own, has_recon
    )

    src_sel = int(state[defs.META_SRC_CELL])
    aux_sel = int(state[defs.META_AUX_CELL])
    in_battle = int(state[defs.META_BATTLE_INIT]) >= 0

    # 1. Board (19 cells, canonical owner: 0=me, 1=opp)
    for c in range(defs.N_CELLS):
        t = int(cells[c, defs.COL_TYPE])
        if t == defs.T_NONE:
            for f in range(TILE_FEAT_DIM):
                board_out[c, f] = 0.0
            continue
        owner = int(cells[c, defs.COL_OWNER])
        rot = int(cells[c, defs.COL_ROT])
        dmg = int(cells[c, defs.COL_DMG])
        flags = int(cells[c, defs.COL_FLAGS]) & 0xFF
        owner_slot = 0 if owner == me else 1

        avail_tr = 1 if ((not in_battle) and has_tr[c] != 0 and is_netted[c] == 0 and (flags & defs.CFLAG_USED_TRANSPORT) == 0) else 0
        avail_mob = 1 if ((not in_battle) and IS_MOBILE[t] != 0 and is_netted[c] == 0 and (flags & defs.CFLAG_USED_MOBILITY) == 0) else 0
        hijacked = 1 if int(mod_own[c]) != owner else 0
        sel = 1 if (c == src_sel or c == aux_sel) else 0

        _write_tile_feat(
            board_out[c],
            t, rot, dmg, int(pending[c]), owner_slot,
            int(buff_m[c]), int(buff_r[c]), int(buff_i[c]),
            int(is_netted[c]), avail_tr, avail_mob,
            int(has_med[c]), int(has_qm[c]), int(extra_act[c]), hijacked, sel,
        )

    # 2. Hands
    me_idx = me - 1
    me_pile_off = defs.PILES_OFF + me_idx * defs.PILE_LEN
    me_ptr = int(state[defs.PILE_PTR_OFF + me_idx])
    me_hlen = int(state[defs.HAND_LEN_OFF + me_idx])

    for h in range(defs.HAND_SIZE):
        if h < me_hlen:
            my_hand_mask_out[h] = True
            t = int(state[me_pile_off + me_ptr + h])
            _write_tile_feat(my_hand_out[h], t, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        else:
            my_hand_mask_out[h] = False
            for f in range(TILE_FEAT_DIM):
                my_hand_out[h, f] = 0.0

    opp_idx = opp - 1
    opp_pile_off = defs.PILES_OFF + opp_idx * defs.PILE_LEN
    opp_ptr = int(state[defs.PILE_PTR_OFF + opp_idx])
    opp_hlen = int(state[defs.HAND_LEN_OFF + opp_idx])

    for h in range(defs.HAND_SIZE):
        if h < opp_hlen:
            opp_hand_mask_out[h] = True
            t = int(state[opp_pile_off + opp_ptr + h])
            _write_tile_feat(opp_hand_out[h], t, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        else:
            opp_hand_mask_out[h] = False
            for f in range(TILE_FEAT_DIM):
                opp_hand_out[h, f] = 0.0

    # 3. Unordered deck statistics (0=my deck, 1=opp deck)
    my_deck_left = _fill_deck_stats(state, me, deck_stats_out[0])
    opp_deck_left = _fill_deck_stats(state, opp, deck_stats_out[1])

    # 4. Global state meta (47 floats)
    for g in range(GLOBAL_FEAT_DIM):
        global_out[g] = 0.0

    off = 0
    phase = int(state[defs.META_PHASE])
    if 0 <= phase < 4:
        global_out[off + phase] = 1.0
    off += 4

    stage = int(state[defs.META_STAGE])
    if 0 <= stage < defs.N_STAGES:
        global_out[off + stage] = 1.0
    off += defs.N_STAGES

    atok = int(state[defs.META_ACTIVE_TOKEN])
    if 0 <= atok < defs.N_ATOKS:
        global_out[off + atok] = 1.0
    off += defs.N_ATOKS

    turn_norm = float(state[defs.META_TURN]) / 80.0
    global_out[off + 0] = turn_norm if turn_norm < 1.5 else 1.5
    global_out[off + 1] = float(state[defs.META_PLACEMENTS_LEFT]) / float(defs.MAX_PLACEMENTS)
    global_out[off + 2] = float(state[defs.META_FINAL_LEFT]) / float(defs.FINAL_TURNS)
    global_out[off + 3] = float(my_deck_left) / float(defs.DECK_LEN)
    global_out[off + 4] = float(opp_deck_left) / float(defs.DECK_LEN)
    global_out[off + 5] = 1.0 if my_deck_left == 0 else 0.0
    global_out[off + 6] = 1.0 if opp_deck_left == 0 else 0.0
    global_out[off + 7] = _effective_hq_hp(state, me) / HQ_MAX_HP
    global_out[off + 8] = _effective_hq_hp(state, opp) / HQ_MAX_HP
    global_out[off + 9] = float(me_hlen - opp_hlen) / float(defs.HAND_SIZE)
    b_init = int(state[defs.META_BATTLE_INIT])
    global_out[off + 10] = float(b_init + 1) / float(defs.MAX_INITIATIVE + 1) if b_init >= 0 else 0.0
    off += 11

    my_army = int(state[defs.META_ARMY_P1]) if me == defs.OWNER_P1 else int(state[defs.META_ARMY_P2])
    opp_army = int(state[defs.META_ARMY_P2]) if me == defs.OWNER_P1 else int(state[defs.META_ARMY_P1])
    if 0 <= my_army < defs.N_ARMIES:
        global_out[off + my_army] = 1.0
    off += defs.N_ARMIES
    if 0 <= opp_army < defs.N_ARMIES:
        global_out[off + opp_army] = 1.0
    off += defs.N_ARMIES

    global_out[off + 0] = 1.0 if has_recon[me] != 0 else 0.0
    global_out[off + 1] = 1.0 if has_recon[opp] != 0 else 0.0


@njit(cache=True, nogil=True)
def _compute_v4_tactical_features(
    state,
    cells,
    me: int,
    opp: int,
    is_netted,
    buff_m,
    buff_r,
    buff_i,
    extra_act,
    mod_own,
    board_tac_out,
    global_tac_out,
):
    """
    Compute C6-equivariant, zero-hidden-leak v4 tactical input planes:
      * Empty-hex friendly/hijacked aura fields, enemy hazard/attack threat fields,
        and HQ ranged Line-of-Sight bodyguard interception planes (`board_tac_out[19, 24]`)
      * Exact immediate `battle.fast_battle()` per-hex & global outcomes (`global_tac_out[8]`)
    """
    for c in range(defs.N_CELLS):
        for f in range(BOARD_TACTICAL_DIM):
            board_tac_out[c, f] = 0.0
        if cells[c, defs.COL_TYPE] == defs.T_NONE:
            board_tac_out[c, BT_IS_EMPTY] = 1.0
    for g in range(GLOBAL_TACTICAL_DIM):
        global_tac_out[g] = 0.0

    # --- 1. Directional Aura Fields, Hazards, Attack Threats & HQ Bodyguard LOS ---
    for src in range(defs.N_CELLS):
        t = int(cells[src, defs.COL_TYPE])
        if t == defs.T_NONE or is_netted[src] != 0:
            continue
        own = int(cells[src, defs.COL_OWNER])
        eff_own = int(mod_own[src])
        rot = int(cells[src, defs.COL_ROT])

        # 1a. Friendly / Scoper-hijacked module & HQ auras on adjacent hexes (incl. empty!)
        if eff_own == me:
            if (
                HAS_MOD_MELEE[t] != 0
                or HAS_MOD_RANGED[t] != 0
                or HAS_MOD_INIT[t] != 0
                or HAS_MEDIC[t] != 0
                or HAS_TRANSPORT[t] != 0
                or HAS_QM[t] != 0
                or HAS_EXTRA_ACT[t] != 0
            ):
                for d in range(defs.N_DIRS):
                    nb = int(board.NEIGHBORS[src, d])
                    if nb < 0:
                        continue
                    if HAS_MOD_MELEE[t] != 0:
                        v = int(MOD_MELEE_ROT[t, rot, d])
                        if v > 0:
                            board_tac_out[nb, BT_AURA_MY_MELEE] += float(v) / BUFF_NORM
                    if HAS_MOD_RANGED[t] != 0:
                        v = int(MOD_RANGED_ROT[t, rot, d])
                        if v > 0:
                            board_tac_out[nb, BT_AURA_MY_RANGED] += float(v) / BUFF_NORM
                    if HAS_MOD_INIT[t] != 0:
                        v = int(MOD_INIT_ROT[t, rot, d])
                        if v > 0:
                            board_tac_out[nb, BT_AURA_MY_INIT] += float(v) / BUFF_NORM
                    if HAS_MEDIC[t] != 0 and MOD_MEDIC_ROT[t, rot, d] > 0:
                        board_tac_out[nb, BT_AURA_MY_MEDIC] = 1.0
                    if HAS_TRANSPORT[t] != 0 and MOD_TRANSPORT_ROT[t, rot, d] > 0:
                        board_tac_out[nb, BT_AURA_MY_TRANSPORT] = 1.0
                    if HAS_QM[t] != 0 and MOD_QM_ROT[t, rot, d] > 0:
                        board_tac_out[nb, BT_AURA_MY_QM] = 1.0
                    if HAS_EXTRA_ACT[t] != 0:
                        v = int(MOD_EXTRA_ACT_ROT[t, rot, d])
                        if v > 0:
                            board_tac_out[nb, BT_AURA_MY_EXTRA_ACT] += float(v)
        elif HAS_ENEMY_INIT[t] != 0:
            # Enemy-controlled Saboteur debuff field
            for d in range(defs.N_DIRS):
                nb = int(board.NEIGHBORS[src, d])
                if nb >= 0:
                    v = int(MOD_ENEMY_INIT_ROT[t, rot, d])
                    if v > 0:
                        board_tac_out[nb, BT_HAZARD_OPP_SABOTEUR] += float(v) / 2.0

        # 1b. Enemy Scoper hazard & Directional Nets (own-based, un-netted)
        if own == opp and HAS_SCOPER[t] != 0:
            for d in range(defs.N_DIRS):
                nb = int(board.NEIGHBORS[src, d])
                if nb >= 0 and MOD_SCOPER_ROT[t, rot, d] > 0:
                    board_tac_out[nb, BT_HAZARD_OPP_SCOPER] = 1.0

        if HAS_NET[t] != 0:
            col_net = BT_AURA_MY_NET if own == me else BT_HAZARD_OPP_NET
            for d in range(defs.N_DIRS):
                nb = int(board.NEIGHBORS[src, d])
                if nb >= 0 and NET_ROT[t, rot, d] > 0:
                    board_tac_out[nb, col_net] = 1.0

        # 1c. Attack Threat Fields (melee, ranged LOS, Gauss) + HQ Bodyguard LOS
        if INIT_MASK[t] != 0:
            emask = battle.eff_init_mask(t, int(buff_i[src]), int(extra_act[src]))
            n_acts = 0
            max_init = -1
            for lvl in range(N_INIT_SLOTS):
                if (emask >> lvl) & 1:
                    n_acts += 1
                    max_init = lvl
            if n_acts > 0:
                src_is_hq = int(CATEGORY[t]) == CAT_HQ
                is_opp_atk = own == opp
                init_norm = float(max_init + 1) / float(N_INIT_SLOTS)
                col_m = BT_THREAT_OPP_MELEE if is_opp_atk else BT_THREAT_MY_MELEE
                col_r = BT_THREAT_OPP_RANGED if is_opp_atk else BT_THREAT_MY_RANGED
                col_g = BT_THREAT_OPP_GAUSS if is_opp_atk else BT_THREAT_MY_GAUSS
                col_blk = BT_BLOCK_OPP_TO_MY_HQ if is_opp_atk else BT_BLOCK_MY_TO_OPP_HQ
                target_own = me if is_opp_atk else opp

                if HAS_MELEE[t] != 0:
                    bm_buff = int(buff_m[src])
                    for d in range(defs.N_DIRS):
                        bm = int(ATTACK_ROT[t, rot, d])
                        if bm <= 0:
                            continue
                        nb = int(board.NEIGHBORS[src, d])
                        if nb < 0:
                            continue
                        nb_t = int(cells[nb, defs.COL_TYPE])
                        if src_is_hq and nb_t != defs.T_NONE and int(CATEGORY[nb_t]) == CAT_HQ:
                            continue
                        eff_m = bm + bm_buff
                        if eff_m <= 0:
                            continue
                        board_tac_out[nb, col_m] += float(eff_m * n_acts) / ATK_NORM
                        if is_opp_atk and init_norm > board_tac_out[nb, BT_THREAT_OPP_MAX_INIT]:
                            board_tac_out[nb, BT_THREAT_OPP_MAX_INIT] = init_norm

                if HAS_RANGED[t] != 0:
                    br_buff = int(buff_r[src])
                    for d in range(defs.N_DIRS):
                        br = int(RANGED_ROT[t, rot, d])
                        if br <= 0:
                            continue
                        eff_r = br + br_buff
                        if eff_r <= 0:
                            continue
                        r_val = float(eff_r * n_acts) / ATK_NORM
                        rlen = int(board.RAY_LEN[src, d])
                        for step in range(rlen):
                            tgt = int(board.RAYS[src, d, step])
                            tgt_own = int(cells[tgt, defs.COL_OWNER])
                            tgt_t = int(cells[tgt, defs.COL_TYPE])
                            if tgt_own == target_own:
                                if src_is_hq and int(CATEGORY[tgt_t]) == CAT_HQ:
                                    break
                                board_tac_out[tgt, col_r] += r_val
                                if is_opp_atk and init_norm > board_tac_out[tgt, BT_THREAT_OPP_MAX_INIT]:
                                    board_tac_out[tgt, BT_THREAT_OPP_MAX_INIT] = init_norm
                                # Non-HQ shooter has unobstructed LOS to enemy HQ -> mark empty hexes in between!
                                if (not src_is_hq) and int(CATEGORY[tgt_t]) == CAT_HQ:
                                    for k in range(step):
                                        mid = int(board.RAYS[src, d, k])
                                        if cells[mid, defs.COL_TYPE] == defs.T_NONE:
                                            board_tac_out[mid, col_blk] += r_val
                                break
                            else:
                                board_tac_out[tgt, col_r] += r_val
                                if is_opp_atk and init_norm > board_tac_out[tgt, BT_THREAT_OPP_MAX_INIT]:
                                    board_tac_out[tgt, BT_THREAT_OPP_MAX_INIT] = init_norm

                if HAS_PIERCING[t] != 0:
                    for d in range(defs.N_DIRS):
                        bp = int(PIERCING_ROT[t, rot, d])
                        if bp <= 0:
                            continue
                        g_val = float(bp * n_acts) / ATK_NORM
                        rlen = int(board.RAY_LEN[src, d])
                        for step in range(rlen):
                            tgt = int(board.RAYS[src, d, step])
                            board_tac_out[tgt, col_g] += g_val
                            if is_opp_atk and init_norm > board_tac_out[tgt, BT_THREAT_OPP_MAX_INIT]:
                                board_tac_out[tgt, BT_THREAT_OPP_MAX_INIT] = init_norm

    # --- 2. Exact Immediate `battle.fast_battle()` Per-Hex & Global Outcomes ---
    sim_cells = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    hp_before_me = 0
    hp_before_opp = 0
    my_hq_on_board = False
    opp_hq_on_board = False

    for c in range(defs.N_CELLS):
        t = int(cells[c, defs.COL_TYPE])
        o = int(cells[c, defs.COL_OWNER])
        d = int(cells[c, defs.COL_DMG])
        sim_cells[c, defs.COL_TYPE] = t
        sim_cells[c, defs.COL_OWNER] = o
        sim_cells[c, defs.COL_ROT] = cells[c, defs.COL_ROT]
        sim_cells[c, defs.COL_DMG] = d
        sim_cells[c, defs.COL_FLAGS] = cells[c, defs.COL_FLAGS]
        if t != defs.T_NONE and IS_HQ[t] != 0:
            rem = int(HP[t]) - d
            if rem < 0:
                rem = 0
            if o == me:
                hp_before_me = rem
                my_hq_on_board = True
            else:
                hp_before_opp = rem
                opp_hq_on_board = True

    alive_buf = np.empty(defs.N_CELLS, dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)
    battle.fast_battle(sim_cells, alive_buf, dummy_log, 0)

    hp_after_me = 0
    hp_after_opp = 0
    surv_units_me = 0
    surv_units_opp = 0

    for c in range(defs.N_CELLS):
        orig_t = int(cells[c, defs.COL_TYPE])
        if orig_t == defs.T_NONE:
            continue
        sim_t = int(sim_cells[c, defs.COL_TYPE])
        if sim_t != defs.T_NONE:
            board_tac_out[c, BT_SIM_SURVIVES] = 1.0
            hp = float(HP[orig_t])
            orig_dmg = int(cells[c, defs.COL_DMG])
            sim_dmg = int(sim_cells[c, defs.COL_DMG])
            delta = sim_dmg - orig_dmg
            if delta < 0:
                delta = 0
            is_hq = int(IS_HQ[orig_t]) != 0
            dmg_scale = HQ_MAX_HP if is_hq else MAX_UNIT_HP
            d_norm = float(delta) / dmg_scale
            if d_norm > 1.0:
                d_norm = 1.0
            board_tac_out[c, BT_SIM_DMG_TAKEN] = d_norm
            rem_f = hp - float(sim_dmg)
            if rem_f < 0.0:
                rem_f = 0.0
            board_tac_out[c, BT_SIM_REM_HP_RATIO] = (rem_f / hp) if hp > 0.0 else 0.0

            o = int(sim_cells[c, defs.COL_OWNER])
            if is_hq:
                rem_i = int(HP[orig_t]) - sim_dmg
                if rem_i < 0:
                    rem_i = 0
                if o == me:
                    hp_after_me = rem_i
                else:
                    hp_after_opp = rem_i
            else:
                if o == me:
                    surv_units_me += 1
                else:
                    surv_units_opp += 1
        else:
            board_tac_out[c, BT_SIM_SURVIVES] = 0.0
            board_tac_out[c, BT_SIM_DMG_TAKEN] = 1.0
            board_tac_out[c, BT_SIM_REM_HP_RATIO] = 0.0

    dmg_me = hp_before_me - hp_after_me
    if dmg_me < 0:
        dmg_me = 0
    dmg_opp = hp_before_opp - hp_after_opp
    if dmg_opp < 0:
        dmg_opp = 0

    eff_after_me = 20 if ((not my_hq_on_board) and rules._has_hq_in_hand(state, me)) else hp_after_me
    eff_after_opp = 20 if ((not opp_hq_on_board) and rules._has_hq_in_hand(state, opp)) else hp_after_opp

    global_tac_out[GT_SIM_HQ_DMG_ME] = float(dmg_me) / HQ_MAX_HP
    global_tac_out[GT_SIM_HQ_DMG_OPP] = float(dmg_opp) / HQ_MAX_HP
    global_tac_out[GT_SIM_HQ_DMG_DIFF] = float(dmg_opp - dmg_me) / HQ_MAX_HP
    global_tac_out[GT_SIM_MY_HQ_REM] = float(eff_after_me) / HQ_MAX_HP
    global_tac_out[GT_SIM_OPP_HQ_REM] = float(eff_after_opp) / HQ_MAX_HP
    global_tac_out[GT_SIM_LETHAL_OPP] = 1.0 if (opp_hq_on_board and hp_before_opp > 0 and hp_after_opp == 0) else 0.0
    global_tac_out[GT_SIM_LETHAL_ME] = 1.0 if (my_hq_on_board and hp_before_me > 0 and hp_after_me == 0) else 0.0
    udiff = float(surv_units_me - surv_units_opp) / 10.0
    if udiff < -1.0:
        udiff = -1.0
    elif udiff > 1.0:
        udiff = 1.0
    global_tac_out[GT_SIM_UNIT_DIFF] = udiff


@njit(cache=True, nogil=True)
def encode_single_state_v4(
    state,
    board_out,
    my_hand_out,
    my_hand_mask_out,
    opp_hand_out,
    opp_hand_mask_out,
    deck_stats_out,
    global_out,
    board_tac_out,
    global_tac_out,
):
    me = int(state[defs.META_PLAYER])
    opp = 3 - me

    cells = state[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES)
    pending = state[defs.PENDING_DMG_OFF: defs.PENDING_DMG_OFF + defs.PENDING_DMG_LEN]

    is_netted = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_m = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_r = np.empty(defs.N_CELLS, dtype=np.int8)
    buff_i = np.empty(defs.N_CELLS, dtype=np.int8)
    has_tr = np.empty(defs.N_CELLS, dtype=np.int8)
    has_med = np.empty(defs.N_CELLS, dtype=np.int8)
    has_qm = np.empty(defs.N_CELLS, dtype=np.int8)
    extra_act = np.empty(defs.N_CELLS, dtype=np.int8)
    mod_own = np.empty(defs.N_CELLS, dtype=np.int8)
    has_recon = np.empty(3, dtype=np.int8)
    battle.compute_board_modifiers(
        cells, is_netted, buff_m, buff_r, buff_i, has_tr, has_med, has_qm, extra_act, mod_own, has_recon
    )

    src_sel = int(state[defs.META_SRC_CELL])
    aux_sel = int(state[defs.META_AUX_CELL])
    in_battle = int(state[defs.META_BATTLE_INIT]) >= 0

    for c in range(defs.N_CELLS):
        t = int(cells[c, defs.COL_TYPE])
        if t == defs.T_NONE:
            for f in range(TILE_FEAT_DIM):
                board_out[c, f] = 0.0
            continue
        owner = int(cells[c, defs.COL_OWNER])
        rot = int(cells[c, defs.COL_ROT])
        dmg = int(cells[c, defs.COL_DMG])
        flags = int(cells[c, defs.COL_FLAGS]) & 0xFF
        owner_slot = 0 if owner == me else 1

        avail_tr = 1 if ((not in_battle) and has_tr[c] != 0 and is_netted[c] == 0 and (flags & defs.CFLAG_USED_TRANSPORT) == 0) else 0
        avail_mob = 1 if ((not in_battle) and IS_MOBILE[t] != 0 and is_netted[c] == 0 and (flags & defs.CFLAG_USED_MOBILITY) == 0) else 0
        hijacked = 1 if int(mod_own[c]) != owner else 0
        sel = 1 if (c == src_sel or c == aux_sel) else 0

        _write_tile_feat(
            board_out[c],
            t, rot, dmg, int(pending[c]), owner_slot,
            int(buff_m[c]), int(buff_r[c]), int(buff_i[c]),
            int(is_netted[c]), avail_tr, avail_mob,
            int(has_med[c]), int(has_qm[c]), int(extra_act[c]), hijacked, sel,
        )

    me_idx = me - 1
    me_pile_off = defs.PILES_OFF + me_idx * defs.PILE_LEN
    me_ptr = int(state[defs.PILE_PTR_OFF + me_idx])
    me_hlen = int(state[defs.HAND_LEN_OFF + me_idx])
    for h in range(defs.HAND_SIZE):
        if h < me_hlen:
            my_hand_mask_out[h] = True
            t = int(state[me_pile_off + me_ptr + h])
            _write_tile_feat(my_hand_out[h], t, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        else:
            my_hand_mask_out[h] = False
            for f in range(TILE_FEAT_DIM):
                my_hand_out[h, f] = 0.0

    opp_idx = opp - 1
    opp_pile_off = defs.PILES_OFF + opp_idx * defs.PILE_LEN
    opp_ptr = int(state[defs.PILE_PTR_OFF + opp_idx])
    opp_hlen = int(state[defs.HAND_LEN_OFF + opp_idx])
    for h in range(defs.HAND_SIZE):
        if h < opp_hlen:
            opp_hand_mask_out[h] = True
            t = int(state[opp_pile_off + opp_ptr + h])
            _write_tile_feat(opp_hand_out[h], t, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        else:
            opp_hand_mask_out[h] = False
            for f in range(TILE_FEAT_DIM):
                opp_hand_out[h, f] = 0.0

    my_deck_left = _fill_deck_stats(state, me, deck_stats_out[0])
    opp_deck_left = _fill_deck_stats(state, opp, deck_stats_out[1])

    for g in range(GLOBAL_FEAT_DIM):
        global_out[g] = 0.0
    off = 0
    phase = int(state[defs.META_PHASE])
    if 0 <= phase < 4:
        global_out[off + phase] = 1.0
    off += 4
    stage = int(state[defs.META_STAGE])
    if 0 <= stage < defs.N_STAGES:
        global_out[off + stage] = 1.0
    off += defs.N_STAGES
    atok = int(state[defs.META_ACTIVE_TOKEN])
    if 0 <= atok < defs.N_ATOKS:
        global_out[off + atok] = 1.0
    off += defs.N_ATOKS
    turn_norm = float(state[defs.META_TURN]) / 80.0
    global_out[off + 0] = turn_norm if turn_norm < 1.5 else 1.5
    global_out[off + 1] = float(state[defs.META_PLACEMENTS_LEFT]) / float(defs.MAX_PLACEMENTS)
    global_out[off + 2] = float(state[defs.META_FINAL_LEFT]) / float(defs.FINAL_TURNS)
    global_out[off + 3] = float(my_deck_left) / float(defs.DECK_LEN)
    global_out[off + 4] = float(opp_deck_left) / float(defs.DECK_LEN)
    global_out[off + 5] = 1.0 if my_deck_left == 0 else 0.0
    global_out[off + 6] = 1.0 if opp_deck_left == 0 else 0.0
    global_out[off + 7] = _effective_hq_hp(state, me) / HQ_MAX_HP
    global_out[off + 8] = _effective_hq_hp(state, opp) / HQ_MAX_HP
    global_out[off + 9] = float(me_hlen - opp_hlen) / float(defs.HAND_SIZE)
    b_init = int(state[defs.META_BATTLE_INIT])
    global_out[off + 10] = float(b_init + 1) / float(defs.MAX_INITIATIVE + 1) if b_init >= 0 else 0.0
    off += 11
    my_army = int(state[defs.META_ARMY_P1]) if me == defs.OWNER_P1 else int(state[defs.META_ARMY_P2])
    opp_army = int(state[defs.META_ARMY_P2]) if me == defs.OWNER_P1 else int(state[defs.META_ARMY_P1])
    if 0 <= my_army < defs.N_ARMIES:
        global_out[off + my_army] = 1.0
    off += defs.N_ARMIES
    if 0 <= opp_army < defs.N_ARMIES:
        global_out[off + opp_army] = 1.0
    off += defs.N_ARMIES
    global_out[off + 0] = 1.0 if has_recon[me] != 0 else 0.0
    global_out[off + 1] = 1.0 if has_recon[opp] != 0 else 0.0

    # Reuse already-computed board modifiers for v4 tactical planes (no double compute_board_modifiers!)
    _compute_v4_tactical_features(
        state, cells, me, opp,
        is_netted, buff_m, buff_r, buff_i, extra_act, mod_own,
        board_tac_out, global_tac_out,
    )


@njit(cache=True, nogil=True)
def _encode_states_v4_serial(
    states,
    board_out,
    my_hand_out,
    my_hand_mask_out,
    opp_hand_out,
    opp_hand_mask_out,
    deck_stats_out,
    global_out,
    board_tac_out,
    global_tac_out,
):
    n = states.shape[0]
    for i in range(n):
        encode_single_state_v4(
            states[i],
            board_out[i],
            my_hand_out[i],
            my_hand_mask_out[i],
            opp_hand_out[i],
            opp_hand_mask_out[i],
            deck_stats_out[i],
            global_out[i],
            board_tac_out[i],
            global_tac_out[i],
        )


@njit(cache=True, nogil=True, parallel=True)
def _encode_states_v4_into(
    states,
    board_out,
    my_hand_out,
    my_hand_mask_out,
    opp_hand_out,
    opp_hand_mask_out,
    deck_stats_out,
    global_out,
    board_tac_out,
    global_tac_out,
):
    n = states.shape[0]
    for i in prange(n):
        encode_single_state_v4(
            states[i],
            board_out[i],
            my_hand_out[i],
            my_hand_mask_out[i],
            opp_hand_out[i],
            opp_hand_mask_out[i],
            deck_stats_out[i],
            global_out[i],
            board_tac_out[i],
            global_tac_out[i],
        )


@njit(cache=True, nogil=True)
def _encode_states_serial(
    states,
    board_out,
    my_hand_out,
    my_hand_mask_out,
    opp_hand_out,
    opp_hand_mask_out,
    deck_stats_out,
    global_out,
):
    n = states.shape[0]
    for i in range(n):
        encode_single_state(
            states[i],
            board_out[i],
            my_hand_out[i],
            my_hand_mask_out[i],
            opp_hand_out[i],
            opp_hand_mask_out[i],
            deck_stats_out[i],
            global_out[i],
        )


@njit(cache=True, nogil=True, parallel=True)
def _encode_states_into(
    states,
    board_out,
    my_hand_out,
    my_hand_mask_out,
    opp_hand_out,
    opp_hand_mask_out,
    deck_stats_out,
    global_out,
):
    n = states.shape[0]
    for i in prange(n):
        encode_single_state(
            states[i],
            board_out[i],
            my_hand_out[i],
            my_hand_mask_out[i],
            opp_hand_out[i],
            opp_hand_mask_out[i],
            deck_stats_out[i],
            global_out[i],
        )


def encode_states(states_batch: np.ndarray, include_v4: bool = False) -> EncodedBatch:
    arr = np.asarray(states_batch, dtype=np.int8)
    if arr.ndim == 1:
        arr = arr[None, :]
    n = arr.shape[0]

    board_out = np.empty((n, defs.N_CELLS, TILE_FEAT_DIM), dtype=np.float32)
    my_hand_out = np.empty((n, defs.HAND_SIZE, TILE_FEAT_DIM), dtype=np.float32)
    my_hand_mask_out = np.empty((n, defs.HAND_SIZE), dtype=np.bool_)
    opp_hand_out = np.empty((n, defs.HAND_SIZE, TILE_FEAT_DIM), dtype=np.float32)
    opp_hand_mask_out = np.empty((n, defs.HAND_SIZE), dtype=np.bool_)
    deck_stats_out = np.empty((n, 2, N_DECK_TYPES, DECK_STAT_DIM), dtype=np.float32)
    global_out = np.empty((n, GLOBAL_FEAT_DIM), dtype=np.float32)

    if include_v4:
        board_tac_out = np.empty((n, defs.N_CELLS, BOARD_TACTICAL_DIM), dtype=np.float32)
        global_tac_out = np.empty((n, GLOBAL_TACTICAL_DIM), dtype=np.float32)
        if n < 32:
            _encode_states_v4_serial(
                arr, board_out, my_hand_out, my_hand_mask_out,
                opp_hand_out, opp_hand_mask_out, deck_stats_out, global_out,
                board_tac_out, global_tac_out,
            )
        else:
            _encode_states_v4_into(
                arr, board_out, my_hand_out, my_hand_mask_out,
                opp_hand_out, opp_hand_mask_out, deck_stats_out, global_out,
                board_tac_out, global_tac_out,
            )
        return EncodedBatch(
            board_feats=board_out,
            my_hand_feats=my_hand_out,
            my_hand_mask=my_hand_mask_out,
            opp_hand_feats=opp_hand_out,
            opp_hand_mask=opp_hand_mask_out,
            deck_stats=deck_stats_out,
            global_feats=global_out,
            board_tactical=board_tac_out,
            global_tactical=global_tac_out,
        )

    if n < 32:
        _encode_states_serial(
            arr, board_out, my_hand_out, my_hand_mask_out,
            opp_hand_out, opp_hand_mask_out, deck_stats_out, global_out,
        )
    else:
        _encode_states_into(
            arr, board_out, my_hand_out, my_hand_mask_out,
            opp_hand_out, opp_hand_mask_out, deck_stats_out, global_out,
        )
    return EncodedBatch(
        board_feats=board_out,
        my_hand_feats=my_hand_out,
        my_hand_mask=my_hand_mask_out,
        opp_hand_feats=opp_hand_out,
        opp_hand_mask=opp_hand_mask_out,
        deck_stats=deck_stats_out,
        global_feats=global_out,
    )


# --------------------------------------------------------------------------- #
# Exact C6 rotational data augmentation (6x data for free)
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def rotate_state_c6(state, rot_step: int, out_state):
    """Rotate `state` clockwise by `rot_step * 60 deg` (`rot_step` in 0..5)."""
    for i in range(defs.STATE_LEN):
        out_state[i] = state[i]
    if rot_step == 0:
        return

    # 1. Rotate board cells & COL_FLAGS (including QM direction bits 4..6)
    for c in range(defs.N_CELLS):
        src_off = defs.BOARD_OFF + c * defs.CELL_BYTES
        dst_c = int(board.ROT_CELL[rot_step, c])
        dst_off = defs.BOARD_OFF + dst_c * defs.CELL_BYTES
        t = int(state[src_off + defs.COL_TYPE])
        if t == defs.T_NONE:
            for k in range(defs.CELL_BYTES):
                out_state[dst_off + k] = 0
        else:
            out_state[dst_off + defs.COL_TYPE] = t
            out_state[dst_off + defs.COL_OWNER] = state[src_off + defs.COL_OWNER]
            r = int(state[src_off + defs.COL_ROT])
            out_state[dst_off + defs.COL_ROT] = (r + rot_step) % int(ROT_PERIOD[t])
            out_state[dst_off + defs.COL_DMG] = state[src_off + defs.COL_DMG]
            fl = int(state[src_off + defs.COL_FLAGS]) & 0xFF
            qm_raw = (fl & defs.CFLAG_QM_DIR_MASK) >> defs.CFLAG_QM_DIR_SHIFT
            if 1 <= qm_raw <= defs.N_DIRS:
                new_dir = ((qm_raw - 1) + rot_step) % defs.N_DIRS
                fl = (fl & ~defs.CFLAG_QM_DIR_MASK) | ((new_dir + 1) << defs.CFLAG_QM_DIR_SHIFT)
            out_state[dst_off + defs.COL_FLAGS] = fl - 256 if fl >= 128 else fl

        # 2. Rotate PENDING_DMG[19]
        out_state[defs.PENDING_DMG_OFF + dst_c] = state[defs.PENDING_DMG_OFF + c]

    # 3. Rotate selected cell pointers in META
    src_c = int(state[defs.META_SRC_CELL])
    if src_c >= 0:
        out_state[defs.META_SRC_CELL] = board.ROT_CELL[rot_step, src_c]
    aux_c = int(state[defs.META_AUX_CELL])
    if aux_c >= 0:
        out_state[defs.META_AUX_CELL] = board.ROT_CELL[rot_step, aux_c]


@njit(cache=True, nogil=True)
def _move_rot_period_for_state(state) -> int:
    stage = int(state[defs.META_STAGE])
    if stage == defs.STAGE_MOVE_DST:
        src = int(state[defs.META_SRC_CELL])
        if src >= 0:
            t = int(state[defs.BOARD_OFF + src * defs.CELL_BYTES + defs.COL_TYPE])
            if t != defs.T_NONE:
                return int(ROT_PERIOD[t])
    return defs.N_DIRS  # STAGE_QM_CHOICE uses absolute hex direction 0..5


@njit(cache=True, nogil=True)
def rotate_policy_and_mask_c6(state, policy, mask, rot_step: int, out_policy, out_mask):
    """Transform policy & legal mask consistently with `rotate_state_c6(state, rot_step)`."""
    if rot_step == 0:
        for i in range(POLICY_SIZE):
            out_policy[i] = policy[i]
            out_mask[i] = mask[i]
        return

    for i in range(POL_CELL_OFF):
        out_policy[i] = policy[i]
        out_mask[i] = mask[i]
    for i in range(POL_CELL_OFF, POLICY_SIZE):
        out_policy[i] = 0.0
        out_mask[i] = False

    # 1. ACT_CELL (7..25)
    for c in range(defs.N_CELLS):
        src_idx = POL_CELL_OFF + c
        if mask[src_idx] or policy[src_idx] != 0.0:
            dst_idx = POL_CELL_OFF + int(board.ROT_CELL[rot_step, c])
            out_policy[dst_idx] = policy[src_idx]
            out_mask[dst_idx] = mask[src_idx]

    # 2. ACT_MOVE (26..139)
    m_period = _move_rot_period_for_state(state)
    for c in range(defs.N_CELLS):
        dst_c = int(board.ROT_CELL[rot_step, c])
        for r in range(m_period):
            src_idx = POL_MOVE_OFF + c * defs.N_ROTS + r
            if mask[src_idx] or policy[src_idx] != 0.0:
                dst_r = (r + rot_step) % m_period
                dst_idx = POL_MOVE_OFF + dst_c * defs.N_ROTS + dst_r
                out_policy[dst_idx] = policy[src_idx]
                out_mask[dst_idx] = mask[src_idx]

    # 3. ACT_PLACE (140..481)
    me = int(state[defs.META_PLAYER])
    me_idx = me - 1
    pile_off = defs.PILES_OFF + me_idx * defs.PILE_LEN
    ptr = int(state[defs.PILE_PTR_OFF + me_idx])
    hand_len = int(state[defs.HAND_LEN_OFF + me_idx])

    for h in range(hand_len):
        t = int(state[pile_off + ptr + h])
        period = int(ROT_PERIOD[t])
        for c in range(defs.N_CELLS):
            dst_c = int(board.ROT_CELL[rot_step, c])
            for r in range(period):
                src_idx = POL_PLACE_OFF + (h * defs.N_CELLS + c) * defs.N_ROTS + r
                if not mask[src_idx] and policy[src_idx] == 0.0:
                    continue
                dst_r = (r + rot_step) % period
                dst_idx = POL_PLACE_OFF + (h * defs.N_CELLS + dst_c) * defs.N_ROTS + dst_r
                out_policy[dst_idx] = policy[src_idx]
                out_mask[dst_idx] = mask[src_idx]


@njit(cache=True, nogil=True)
def rotate_action_idx_c6(state, action_idx: int, rot_step: int) -> int:
    if rot_step == 0 or action_idx < POL_CELL_OFF:
        return action_idx
    if action_idx < POL_MOVE_OFF:
        c = action_idx - POL_CELL_OFF
        return POL_CELL_OFF + int(board.ROT_CELL[rot_step, c])
    if action_idx < POL_PLACE_OFF:
        rem = action_idx - POL_MOVE_OFF
        r = rem % defs.N_ROTS
        c = rem // defs.N_ROTS
        dst_c = int(board.ROT_CELL[rot_step, c])
        dst_r = (r + rot_step) % _move_rot_period_for_state(state)
        return POL_MOVE_OFF + dst_c * defs.N_ROTS + dst_r

    rem = action_idx - POL_PLACE_OFF
    r = rem % defs.N_ROTS
    rem //= defs.N_ROTS
    c = rem % defs.N_CELLS
    h = rem // defs.N_CELLS
    me = int(state[defs.META_PLAYER])
    me_idx = me - 1
    t = int(state[defs.PILES_OFF + me_idx * defs.PILE_LEN + int(state[defs.PILE_PTR_OFF + me_idx]) + h])
    dst_c = int(board.ROT_CELL[rot_step, c])
    dst_r = (r + rot_step) % int(ROT_PERIOD[t])
    return POL_PLACE_OFF + (h * defs.N_CELLS + dst_c) * defs.N_ROTS + dst_r


@njit(cache=True, nogil=True, parallel=True)
def augment_batch_c6_jit(states, policies, masks, rot_steps, out_states, out_policies, out_masks):
    n = states.shape[0]
    for i in prange(n):
        r = int(rot_steps[i])
        rotate_state_c6(states[i], r, out_states[i])
        rotate_policy_and_mask_c6(states[i], policies[i], masks[i], r, out_policies[i], out_masks[i])


def augment_batch_c6(
    states: np.ndarray,
    policies: np.ndarray,
    masks: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = states.shape[0]
    rot_steps = rng.integers(0, defs.N_ROTS, size=n, dtype=np.int8)
    out_s = np.empty_like(states)
    out_p = np.empty_like(policies)
    out_m = np.empty_like(masks)
    augment_batch_c6_jit(states, policies, masks, rot_steps, out_s, out_p, out_m)
    return out_s, out_p, out_m
