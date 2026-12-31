"""
nhex.engine.rules: Engine v3 Numba rules, legal actions, validation, and transitions.

Supports the full Hegemony & Borgo ruleset:
  * Turn flow: [STAGE_DISCARD] -> STAGE_PLACE -> (sub-stages as needed) -> END
  * Unified Movement: Move token, innate Mobility (1x/turn), Transport (1x/turn per connected unit)
  * Instant Action Tokens: Battle (ends turn), Move, Sniper, Push Back (opponent picks dst), Grenade
  * Resumable Battle stages: Quartermaster conversion (STAGE_QM_CHOICE) & Medic (STAGE_MEDIC_PICK/TARGET)
"""
import numpy as np
from numba import njit

from .. import board, defs
from ..tiles import (
    ATTACK_ROT,
    CAT_HQ,
    CAT_MODULE,
    CAT_TOKEN,
    CAT_UNIT,
    CATEGORY,
    HAS_MELEE,
    HAS_RANGED,
    HP,
    IS_CLOWN,
    IS_HQ,
    IS_MOBILE,
    IS_PLACEABLE,
    IS_TOKEN,
    RANGED_ROT,
    ROT_PERIOD,
    TOKEN_KIND,
)
from . import battle

# --------------------------------------------------------------------------- #
# validation error codes
# --------------------------------------------------------------------------- #
ERR_OK = 0
ERR_DONE = 1
ERR_BAD_KIND = 2
ERR_BAD_STAGE = 3
ERR_BAD_HAND = 4
ERR_BAD_CELL = 5
ERR_BAD_ROT = 6
ERR_CELL_OCCUPIED = 7
ERR_NOT_PLACEABLE = 8
ERR_NOT_TOKEN = 9
ERR_TOKEN_FORBIDDEN = 10
ERR_NO_PLACEMENTS = 11
ERR_CANNOT_END = 12
ERR_ILLEGAL_SUBACTION = 13

ERRORS = (
    "ok",
    "game is already finished",
    "unknown action kind",
    "action not allowed in current stage",
    "hand index out of range",
    "cell index out of range",
    "rotation out of range for this tile",
    "cell is already occupied",
    "tile cannot be placed on the board",
    "tile is not an action token",
    "action token cannot be played right now (no valid targets or forbidden)",
    "no placements remaining this turn",
    "cannot end turn right now",
    "sub-action target/destination is not legal",
)


# --------------------------------------------------------------------------- #
# low-level views & helpers
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _cells_view(state):
    return state[defs.BOARD_OFF: defs.BOARD_OFF + defs.BOARD_LEN].reshape(defs.N_CELLS, defs.CELL_BYTES)


@njit(cache=True, nogil=True)
def _pending_view(state):
    return state[defs.PENDING_DMG_OFF: defs.PENDING_DMG_OFF + defs.PENDING_DMG_LEN]


@njit(cache=True, nogil=True)
def _draw_target_for_turn(turn: int) -> int:
    if turn < len(defs.DRAW_TARGET_BY_TURN):
        return defs.DRAW_TARGET_BY_TURN[turn]
    return defs.HAND_SIZE


@njit(cache=True, nogil=True)
def hq_cell(state, player: int) -> int:
    cells = _cells_view(state)
    for c in range(defs.N_CELLS):
        if cells[c, defs.COL_OWNER] == player and IS_HQ[cells[c, defs.COL_TYPE]]:
            return c
    return -1


@njit(cache=True, nogil=True)
def hq_hp(state, player: int) -> int:
    cells = _cells_view(state)
    c = hq_cell(state, player)
    if c < 0:
        return 0
    rem = int(HP[cells[c, defs.COL_TYPE]]) - int(cells[c, defs.COL_DMG])
    return rem if rem > 0 else 0


@njit(cache=True, nogil=True)
def _has_hq_in_hand(state, player: int) -> bool:
    p_idx = player - 1
    pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
    ptr = int(state[defs.PILE_PTR_OFF + p_idx])
    hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
    for h in range(hand_len):
        if IS_HQ[state[pile_off + ptr + h]]:
            return True
    return False


@njit(cache=True, nogil=True)
def draw_to(state, player: int, target: int) -> int:
    p_idx = player - 1
    ptr = int(state[defs.PILE_PTR_OFF + p_idx])
    hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
    if hand_len >= target:
        return 0
    undrawn = defs.PILE_LEN - ptr - hand_len
    need = target - hand_len
    draw = need if need < undrawn else undrawn
    state[defs.HAND_LEN_OFF + p_idx] = hand_len + draw
    return draw


@njit(cache=True, nogil=True)
def _remove_from_hand(state, player: int, hand_idx: int) -> int:
    p_idx = player - 1
    pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
    ptr_off = defs.PILE_PTR_OFF + p_idx
    len_off = defs.HAND_LEN_OFF + p_idx

    ptr = int(state[ptr_off])
    hand_len = int(state[len_off])
    pos = pile_off + ptr + hand_idx
    tile_type = int(state[pos])

    if hand_idx > 0:
        first_pos = pile_off + ptr
        state[pos] = state[first_pos]
        state[first_pos] = tile_type

    state[ptr_off] = ptr + 1
    state[len_off] = hand_len - 1
    return tile_type


@njit(cache=True, nogil=True)
def _board_is_full(cells) -> bool:
    for c in range(defs.N_CELLS):
        if cells[c, defs.COL_TYPE] == defs.T_NONE:
            return False
    return True


@njit(cache=True, nogil=True)
def _copy_cells(src, dst):
    for c in range(defs.N_CELLS):
        for k in range(defs.CELL_BYTES):
            dst[c, k] = src[c, k]


@njit(cache=True, nogil=True)
def _clear_turn_flags(cells):
    for c in range(defs.N_CELLS):
        fl = (int(cells[c, defs.COL_FLAGS]) & 0xFF) & (~defs.CFLAG_TURN_CLEAR_MASK & 0xFF)
        cells[c, defs.COL_FLAGS] = fl - 256 if fl >= 128 else fl


# --------------------------------------------------------------------------- #
# Movement, Push Back, Sniper, Grenade helper queries
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _unit_has_move_dst(cells, src: int) -> bool:
    t = cells[src, defs.COL_TYPE]
    if t == defs.T_NONE:
        return False
    if ROT_PERIOD[t] > 1:
        return True  # can always rotate in place
    for d in range(defs.N_DIRS):
        nb = board.NEIGHBORS[src, d]
        if nb >= 0 and cells[nb, defs.COL_TYPE] == defs.T_NONE:
            return True
    return False


@njit(cache=True, nogil=True)
def _can_board_move(cells, c: int, player: int, is_netted, has_transport) -> bool:
    """True if `c` is a friendly non-netted tile (Unit, HQ, or Module) with an unused Mobility or Transport move."""
    if cells[c, defs.COL_OWNER] != player or is_netted[c] != 0:
        return False
    t = cells[c, defs.COL_TYPE]
    cat = CATEGORY[t]
    if cat != CAT_UNIT and cat != CAT_HQ and cat != CAT_MODULE:
        return False
    flags = int(cells[c, defs.COL_FLAGS]) & 0xFF
    avail_tr = has_transport[c] != 0 and (flags & defs.CFLAG_USED_TRANSPORT) == 0
    avail_mob = IS_MOBILE[t] != 0 and (flags & defs.CFLAG_USED_MOBILITY) == 0
    if not (avail_tr or avail_mob):
        return False
    return _unit_has_move_dst(cells, c)


@njit(cache=True, nogil=True)
def _push_dst_cells(cells, pusher: int, enemy_cell: int, out_dsts) -> int:
    """Fill `out_dsts` (max 3) with empty hexes away from `pusher` behind `enemy_cell`."""
    push_dir = -1
    for d in range(defs.N_DIRS):
        if board.NEIGHBORS[pusher, d] == enemy_cell:
            push_dir = d
            break
    if push_dir < 0:
        return 0
    cnt = 0
    for delta in (-1, 0, 1):
        dd = (push_dir + delta) % defs.N_DIRS
        nb = board.NEIGHBORS[enemy_cell, dd]
        if nb >= 0 and cells[nb, defs.COL_TYPE] == defs.T_NONE:
            out_dsts[cnt] = nb
            cnt += 1
    return cnt


@njit(cache=True, nogil=True)
def _pusher_valid_enemies(cells, pusher: int, player: int, is_netted, out_enemies) -> int:
    """
    NH 3.0 p. 7, 11, 12:
      * Pusher: ANY own non-netted board tile (HQ, Warrior, or Module).
      * Target: adjacent non-netted enemy tile (HQ, Warrior, or Module) with >=1 push dst.
    """
    if cells[pusher, defs.COL_OWNER] != player or is_netted[pusher] != 0:
        return 0
    if cells[pusher, defs.COL_TYPE] == defs.T_NONE:
        return 0
    enemy = defs.OWNER_P2 if player == defs.OWNER_P1 else defs.OWNER_P1
    tmp_dst = np.empty(3, dtype=np.int8)
    cnt = 0
    for d in range(defs.N_DIRS):
        nb = board.NEIGHBORS[pusher, d]
        if nb < 0 or cells[nb, defs.COL_OWNER] != enemy:
            continue
        if is_netted[nb] != 0:
            continue
        if _push_dst_cells(cells, pusher, nb, tmp_dst) > 0:
            out_enemies[cnt] = nb
            cnt += 1
    return cnt


@njit(cache=True, nogil=True)
def _can_mulligan(state, player: int) -> bool:
    """
    Official 'Bad Draw' (Pechowy dociąg) rule:
    True when the player holds >=1 tile, ALL tiles in hand (including any kept
    from the previous turn) are Instant Action Tokens, AND >=1 tile remains undrawn.
    """
    p_idx = player - 1
    pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
    ptr = int(state[defs.PILE_PTR_OFF + p_idx])
    hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
    if hand_len <= 0:
        return False
    undrawn = defs.PILE_LEN - ptr - hand_len
    if undrawn <= 0:
        return False
    for h in range(hand_len):
        if IS_TOKEN[state[pile_off + ptr + h]] == 0:
            return False
    return True


@njit(cache=True, nogil=True)
def _enter_post_draw_stage(state, player: int) -> None:
    """Choose STAGE_MULLIGAN, STAGE_DISCARD, or STAGE_PLACE after drawing tiles."""
    p_idx = player - 1
    hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
    if _can_mulligan(state, player):
        state[defs.META_STAGE] = defs.STAGE_MULLIGAN
    elif hand_len >= defs.HAND_SIZE:
        state[defs.META_STAGE] = defs.STAGE_DISCARD
    else:
        state[defs.META_STAGE] = defs.STAGE_PLACE
    state[defs.META_PLACEMENTS_LEFT] = defs.MAX_PLACEMENTS


@njit(cache=True, nogil=True)
def _token_is_usable(state, cells, token_kind: int, player: int, is_netted) -> bool:
    if token_kind == defs.ATOK_BATTLE:
        ph = int(state[defs.META_PHASE])
        return ph != defs.PHASE_FINAL and ph != defs.PHASE_OVERTIME

    enemy = defs.OWNER_P2 if player == defs.OWNER_P1 else defs.OWNER_P1

    if token_kind == defs.ATOK_MOVE:
        # NH 3.0 p. 11, 19: Move works on ANY own non-netted board tile, including HQ!
        for c in range(defs.N_CELLS):
            if cells[c, defs.COL_OWNER] != player or is_netted[c] != 0:
                continue
            if _unit_has_move_dst(cells, c):
                return True
        return False

    if token_kind == defs.ATOK_SNIPER:
        for c in range(defs.N_CELLS):
            if cells[c, defs.COL_OWNER] == enemy and not IS_HQ[cells[c, defs.COL_TYPE]]:
                return True
        return False

    if token_kind == defs.ATOK_GRENADE:
        hc = hq_cell(state, player)
        if hc < 0 or is_netted[hc] != 0:
            return False
        for d in range(defs.N_DIRS):
            nb = board.NEIGHBORS[hc, d]
            if nb >= 0 and cells[nb, defs.COL_OWNER] == enemy and not IS_HQ[cells[nb, defs.COL_TYPE]]:
                return True
        return False

    if token_kind == defs.ATOK_PUSH_BACK:
        tmp_e = np.empty(defs.N_DIRS, dtype=np.int8)
        for c in range(defs.N_CELLS):
            if _pusher_valid_enemies(cells, c, player, is_netted, tmp_e) > 0:
                return True
        return False

    if token_kind == defs.ATOK_BOMB:
        # Per NH 3.0 p. 11, 16: Bomb can always be thrown onto any of the 7 inner hexes (even empty)
        return True

    return False


# --------------------------------------------------------------------------- #
# Turn end & battle completion flow
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _check_hq_death(state) -> bool:
    hp1 = hq_hp(state, defs.OWNER_P1)
    hp2 = hq_hp(state, defs.OWNER_P2)
    if hp1 > 0 and hp2 > 0:
        return False
    state[defs.META_DONE] = 1
    if hp1 > 0:
        state[defs.META_WINNER] = defs.OWNER_P1
    elif hp2 > 0:
        state[defs.META_WINNER] = defs.OWNER_P2
    else:
        state[defs.META_WINNER] = defs.WINNER_DRAW
    return True


@njit(cache=True, nogil=True)
def _has_any_stage_place_action(state) -> bool:
    """True if active player has any legal hand placement, token, or board movement in STAGE_PLACE."""
    cells = _cells_view(state)
    player = int(state[defs.META_PLAYER])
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

    # Check board movements (Mobility / Transport)
    if state[defs.META_PHASE] != defs.PHASE_SETUP:
        for c in range(defs.N_CELLS):
            if _can_board_move(cells, c, player, is_netted, has_tr):
                return True

    # Check hand actions (in non-SETUP, any tile in hand can also be voluntarily discarded per NH 3.0 p. 4)
    if state[defs.META_PLACEMENTS_LEFT] <= 0:
        return False
    p_idx = player - 1
    pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
    ptr = int(state[defs.PILE_PTR_OFF + p_idx])
    hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
    if hand_len > 0 and state[defs.META_PHASE] != defs.PHASE_SETUP:
        return True
    has_empty = not _board_is_full(cells)

    for h in range(hand_len):
        t = int(state[pile_off + ptr + h])
        if IS_PLACEABLE[t] and has_empty:
            return True
        if IS_TOKEN[t] and _token_is_usable(state, cells, int(TOKEN_KIND[t]), player, is_netted):
            return True
    return False


@njit(cache=True, nogil=True)
def _end_turn(state, prebattle_cells, log, log_start: int) -> int:
    """Advance turn, clear turn flags, draw tiles, or initiate Final Battle."""
    cells = _cells_view(state)
    _clear_turn_flags(cells)
    state[defs.META_ACTIVE_TOKEN] = defs.ATOK_NONE
    state[defs.META_SRC_CELL] = defs.ACT_NONE
    state[defs.META_AUX_CELL] = defs.ACT_NONE

    phase = int(state[defs.META_PHASE])
    if phase == defs.PHASE_FINAL or phase == defs.PHASE_OVERTIME:
        final_left = int(state[defs.META_FINAL_LEFT]) - 1
        state[defs.META_FINAL_LEFT] = final_left
        if final_left <= 0:
            # Final Battle (from PHASE_FINAL) or Extra Overtime Battle (from PHASE_OVERTIME)
            state[defs.META_PLAYER] = 3 - int(state[defs.META_PLAYER])
            state[defs.META_RETURN_PLAYER] = state[defs.META_PLAYER]
            next_turn = int(state[defs.META_TURN]) + 1
            if next_turn > 127:
                next_turn = 127
            state[defs.META_TURN] = next_turn
            _copy_cells(cells, prebattle_cells)
            reason = defs.BREASON_FINAL if phase == defs.PHASE_FINAL else defs.BREASON_OVERTIME
            finished, log_end = battle.start_battle(state, reason, log, log_start)
            if finished:
                state[defs.META_BATTLE_REASON] = defs.BREASON_NONE
                state[defs.META_ACTIVE_TOKEN] = defs.ATOK_NONE
                _finish_final_battle(state, phase == defs.PHASE_FINAL)
            return log_end

    next_player = 3 - int(state[defs.META_PLAYER])
    state[defs.META_PLAYER] = next_player
    state[defs.META_RETURN_PLAYER] = next_player

    next_turn = int(state[defs.META_TURN]) + 1
    if next_turn > 127:
        next_turn = 127
    state[defs.META_TURN] = next_turn

    if phase == defs.PHASE_SETUP:
        if next_turn == 1:
            state[defs.META_STAGE] = defs.STAGE_PLACE
            state[defs.META_PLACEMENTS_LEFT] = 1
            return log_start
        state[defs.META_PHASE] = defs.PHASE_PLAY

    target = _draw_target_for_turn(next_turn)
    draw_to(state, next_player, target)

    p_idx = next_player - 1
    ptr = int(state[defs.PILE_PTR_OFF + p_idx])
    hand_len = int(state[defs.HAND_LEN_OFF + p_idx])

    if state[defs.META_PHASE] == defs.PHASE_PLAY:
        undrawn = defs.PILE_LEN - ptr - hand_len
        if undrawn == 0:
            state[defs.META_PHASE] = defs.PHASE_FINAL
            state[defs.META_FINAL_LEFT] = defs.FINAL_TURNS

    _enter_post_draw_stage(state, next_player)
    return log_start


@njit(cache=True, nogil=True)
def _finish_final_battle(state, allow_overtime: bool) -> None:
    """
    Resolve end of Final Battle or Extra Overtime Battle.
    If `allow_overtime` is True and both HQs survived with identical HP > 0,
    start PHASE_OVERTIME (1 extra turn each + 1 Extra Battle).
    """
    hp1 = hq_hp(state, defs.OWNER_P1)
    hp2 = hq_hp(state, defs.OWNER_P2)
    if hp1 > hp2:
        state[defs.META_DONE] = 1
        state[defs.META_WINNER] = defs.OWNER_P1
        return
    if hp2 > hp1:
        state[defs.META_DONE] = 1
        state[defs.META_WINNER] = defs.OWNER_P2
        return

    # Tie: if both HQs survived and overtime hasn't been played yet -> PHASE_OVERTIME!
    if allow_overtime and hp1 > 0:
        cells = _cells_view(state)
        _clear_turn_flags(cells)
        state[defs.META_PHASE] = defs.PHASE_OVERTIME
        state[defs.META_FINAL_LEFT] = defs.FINAL_TURNS
        cur_p = int(state[defs.META_PLAYER])  # player who first emptied their pile!
        state[defs.META_RETURN_PLAYER] = cur_p
        draw_to(state, cur_p, defs.HAND_SIZE)
        _enter_post_draw_stage(state, cur_p)
        return

    state[defs.META_DONE] = 1
    state[defs.META_WINNER] = defs.WINNER_DRAW


@njit(cache=True, nogil=True)
def _after_battle_finished(state, prebattle_cells, log, log_pos: int) -> int:
    reason = int(state[defs.META_BATTLE_REASON])
    state[defs.META_BATTLE_REASON] = defs.BREASON_NONE
    state[defs.META_ACTIVE_TOKEN] = defs.ATOK_NONE

    if reason == defs.BREASON_FINAL:
        _finish_final_battle(state, True)
        return log_pos

    if reason == defs.BREASON_OVERTIME:
        _finish_final_battle(state, False)
        return log_pos

    if _check_hq_death(state):
        return log_pos

    if reason == defs.BREASON_TOKEN or reason == defs.BREASON_BOARD_FULL:
        # Per NH 3.0 p. 5: ANY Battle (Battle token OR full board) ends the active player's turn immediately!
        return _end_turn(state, prebattle_cells, log, log_pos)

    return log_pos


@njit(cache=True, nogil=True)
def _return_to_place_or_end(state, prebattle_cells, log, log_pos: int) -> int:
    state[defs.META_PLAYER] = state[defs.META_RETURN_PLAYER]
    state[defs.META_STAGE] = defs.STAGE_PLACE
    state[defs.META_ACTIVE_TOKEN] = defs.ATOK_NONE
    state[defs.META_SRC_CELL] = defs.ACT_NONE
    state[defs.META_AUX_CELL] = defs.ACT_NONE
    if state[defs.META_PHASE] == defs.PHASE_SETUP:
        return _end_turn(state, prebattle_cells, log, log_pos)
    if not _has_any_stage_place_action(state):
        return _end_turn(state, prebattle_cells, log, log_pos)
    return log_pos


# --------------------------------------------------------------------------- #
# Public JIT API: legal_actions
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _emit(actions_out, count: int, cap: int, kind: int, hand: int, cell: int, rot: int) -> int:
    if count >= cap:
        return -1
    actions_out[count, defs.ACT_KIND] = kind
    actions_out[count, defs.ACT_HAND] = hand
    actions_out[count, defs.ACT_CELL] = cell
    actions_out[count, defs.ACT_ROT] = rot
    return count + 1


@njit(cache=True, nogil=True)
def legal_actions(state, actions_out) -> int:
    """
    Fill `actions_out` (int8[cap, ACTION_LEN]) with all canonical legal actions.
    Duplicate tile types in hand are emitted once (first hand_idx).
    Returns action count (0 when done, -1 on overflow).
    """
    if state[defs.META_DONE] != 0:
        return 0

    cap = actions_out.shape[0]
    count = 0

    player = int(state[defs.META_PLAYER])
    stage = int(state[defs.META_STAGE])
    phase = int(state[defs.META_PHASE])
    cells = _cells_view(state)

    # --- STAGE_MULLIGAN (Bad draw: all Instant Action Tokens -> discard whole hand or keep) ---
    if stage == defs.STAGE_MULLIGAN:
        # ACT_DISCARD(0) = mulligan (discard entire hand & redraw), ACT_END = keep hand
        count = _emit(actions_out, count, cap, defs.ACT_DISCARD, 0, defs.ACT_NONE, defs.ACT_NONE)
        if count < 0:
            return -1
        count = _emit(actions_out, count, cap, defs.ACT_END, defs.ACT_NONE, defs.ACT_NONE, defs.ACT_NONE)
        if count < 0:
            return -1
        return count

    # --- STAGE_DISCARD ---
    if stage == defs.STAGE_DISCARD:
        p_idx = player - 1
        pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
        ptr = int(state[defs.PILE_PTR_OFF + p_idx])
        hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
        for h in range(hand_len):
            t = state[pile_off + ptr + h]
            dup = False
            for prev in range(h):
                if state[pile_off + ptr + prev] == t:
                    dup = True
                    break
            if dup:
                continue
            count = _emit(actions_out, count, cap, defs.ACT_DISCARD, h, defs.ACT_NONE, defs.ACT_NONE)
            if count < 0:
                return -1
        return count

    # Compute board modifiers once for all board-dependent stages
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

    # --- STAGE_PLACE ---
    if stage == defs.STAGE_PLACE:
        p_idx = player - 1
        pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
        ptr = int(state[defs.PILE_PTR_OFF + p_idx])
        hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
        placements_left = int(state[defs.META_PLACEMENTS_LEFT])

        if placements_left > 0:
            for h in range(hand_len):
                t = int(state[pile_off + ptr + h])
                dup = False
                for prev in range(h):
                    if state[pile_off + ptr + prev] == t:
                        dup = True
                        break
                if dup:
                    continue

                if IS_PLACEABLE[t]:
                    period = int(ROT_PERIOD[t])
                    for c in range(defs.N_CELLS):
                        if cells[c, defs.COL_TYPE] != defs.T_NONE:
                            continue
                        for r in range(period):
                            count = _emit(actions_out, count, cap, defs.ACT_PLACE, h, c, r)
                            if count < 0:
                                return -1
                elif IS_TOKEN[t]:
                    if _token_is_usable(state, cells, int(TOKEN_KIND[t]), player, is_netted):
                        count = _emit(actions_out, count, cap, defs.ACT_TOKEN, h, defs.ACT_NONE, defs.ACT_NONE)
                        if count < 0:
                            return -1

                # Per NH 3.0 p. 4: player may voluntarily discard any drawn tile (except HQ in SETUP)
                if phase != defs.PHASE_SETUP and not IS_HQ[t]:
                    count = _emit(actions_out, count, cap, defs.ACT_DISCARD, h, defs.ACT_NONE, defs.ACT_NONE)
                    if count < 0:
                        return -1

        # Board-initiated moves (Mobility / Transport)
        if phase != defs.PHASE_SETUP:
            for c in range(defs.N_CELLS):
                if _can_board_move(cells, c, player, is_netted, has_tr):
                    count = _emit(actions_out, count, cap, defs.ACT_SELECT, defs.ACT_NONE, c, defs.ACT_NONE)
                    if count < 0:
                        return -1

            # Explicit END TURN (forbidden only if holding HQ in SETUP)
            if not _has_hq_in_hand(state, player):
                count = _emit(actions_out, count, cap, defs.ACT_END, defs.ACT_NONE, defs.ACT_NONE, defs.ACT_NONE)
                if count < 0:
                    return -1
        return count

    # --- STAGE_SELECT_TARGET (Sniper / Grenade) ---
    if stage == defs.STAGE_SELECT_TARGET:
        atok = int(state[defs.META_ACTIVE_TOKEN])
        enemy = defs.OWNER_P2 if player == defs.OWNER_P1 else defs.OWNER_P1
        if atok == defs.ATOK_SNIPER:
            for c in range(defs.N_CELLS):
                if cells[c, defs.COL_OWNER] == enemy and not IS_HQ[cells[c, defs.COL_TYPE]]:
                    count = _emit(actions_out, count, cap, defs.ACT_SELECT, defs.ACT_NONE, c, defs.ACT_NONE)
                    if count < 0:
                        return -1
        elif atok == defs.ATOK_GRENADE:
            hc = hq_cell(state, player)
            if hc >= 0 and is_netted[hc] == 0:
                for d in range(defs.N_DIRS):
                    nb = board.NEIGHBORS[hc, d]
                    if nb >= 0 and cells[nb, defs.COL_OWNER] == enemy and not IS_HQ[cells[nb, defs.COL_TYPE]]:
                        count = _emit(actions_out, count, cap, defs.ACT_SELECT, defs.ACT_NONE, nb, defs.ACT_NONE)
                        if count < 0:
                            return -1
        elif atok == defs.ATOK_BOMB:
            for c in range(defs.N_CELLS):
                if board.IS_INNER_CELL[c] != 0:
                    count = _emit(actions_out, count, cap, defs.ACT_SELECT, defs.ACT_NONE, c, defs.ACT_NONE)
                    if count < 0:
                        return -1
        return count

    # --- STAGE_MOVE_SRC (Move token: pick ANY own non-netted tile, incl. HQ, with valid dst) ---
    if stage == defs.STAGE_MOVE_SRC:
        for c in range(defs.N_CELLS):
            if cells[c, defs.COL_OWNER] != player or is_netted[c] != 0:
                continue
            if _unit_has_move_dst(cells, c):
                count = _emit(actions_out, count, cap, defs.ACT_SELECT, defs.ACT_NONE, c, defs.ACT_NONE)
                if count < 0:
                    return -1
        return count

    # --- STAGE_MOVE_DST (Move / Mobility / Transport: pick adjacent empty hex+rot or rotate in place) ---
    if stage == defs.STAGE_MOVE_DST:
        src = int(state[defs.META_SRC_CELL])
        t = int(cells[src, defs.COL_TYPE])
        cur_rot = int(cells[src, defs.COL_ROT])
        period = int(ROT_PERIOD[t])
        # Rotate in place
        if period > 1:
            for r in range(period):
                if r == cur_rot:
                    continue
                count = _emit(actions_out, count, cap, defs.ACT_MOVE, defs.ACT_NONE, src, r)
                if count < 0:
                    return -1
        # Move to empty hexes at distance 1 (or distance 2 via empty hex when Outpost Recon Center is active!)
        reachable = np.zeros(defs.N_CELLS, dtype=np.int8)
        recon_active = has_recon[player] != 0
        for d in range(defs.N_DIRS):
            nb = board.NEIGHBORS[src, d]
            if nb < 0 or cells[nb, defs.COL_TYPE] != defs.T_NONE:
                continue
            reachable[nb] = 1
            if recon_active:
                for d2 in range(defs.N_DIRS):
                    nb2 = board.NEIGHBORS[nb, d2]
                    if nb2 >= 0 and nb2 != src and cells[nb2, defs.COL_TYPE] == defs.T_NONE:
                        reachable[nb2] = 1
        for dst in range(defs.N_CELLS):
            if reachable[dst] == 0:
                continue
            for r in range(period):
                count = _emit(actions_out, count, cap, defs.ACT_MOVE, defs.ACT_NONE, dst, r)
                if count < 0:
                    return -1
        return count

    # --- STAGE_PUSH_SRC ---
    if stage == defs.STAGE_PUSH_SRC:
        tmp_e = np.empty(defs.N_DIRS, dtype=np.int8)
        for c in range(defs.N_CELLS):
            if _pusher_valid_enemies(cells, c, player, is_netted, tmp_e) > 0:
                count = _emit(actions_out, count, cap, defs.ACT_SELECT, defs.ACT_NONE, c, defs.ACT_NONE)
                if count < 0:
                    return -1
        return count

    # --- STAGE_PUSH_ENEMY ---
    if stage == defs.STAGE_PUSH_ENEMY:
        src = int(state[defs.META_SRC_CELL])
        tmp_e = np.empty(defs.N_DIRS, dtype=np.int8)
        ne = _pusher_valid_enemies(cells, src, player, is_netted, tmp_e)
        for i in range(ne):
            count = _emit(actions_out, count, cap, defs.ACT_SELECT, defs.ACT_NONE, int(tmp_e[i]), defs.ACT_NONE)
            if count < 0:
                return -1
        return count

    # --- STAGE_PUSH_DST (opponent picks destination hex!) ---
    if stage == defs.STAGE_PUSH_DST:
        src = int(state[defs.META_SRC_CELL])
        en_c = int(state[defs.META_AUX_CELL])
        tmp_d = np.empty(3, dtype=np.int8)
        nd = _push_dst_cells(cells, src, en_c, tmp_d)
        for i in range(nd):
            count = _emit(actions_out, count, cap, defs.ACT_SELECT, defs.ACT_NONE, int(tmp_d[i]), defs.ACT_NONE)
            if count < 0:
                return -1
        return count

    # --- STAGE_MEDIC_PICK (Mandatory Medic per NH 3.0 p. 12: pick which Medic saves) ---
    if stage == defs.STAGE_MEDIC_PICK:
        pending = _pending_view(state)
        meds = np.empty(defs.N_CELLS, dtype=np.int8)
        nm = battle.find_usable_medics(cells, pending, is_netted, mod_own, player, meds)
        for i in range(nm):
            count = _emit(actions_out, count, cap, defs.ACT_SELECT, defs.ACT_NONE, int(meds[i]), defs.ACT_NONE)
            if count < 0:
                return -1
        return count

    # --- STAGE_MEDIC_TARGET (Resumable battle / Bomb) ---
    if stage == defs.STAGE_MEDIC_TARGET:
        pending = _pending_view(state)
        m_cell = int(state[defs.META_SRC_CELL])
        tgts = np.empty(defs.N_DIRS, dtype=np.int8)
        nt = battle.medic_protected_wounded(cells, pending, is_netted, mod_own, m_cell, tgts)
        for i in range(nt):
            count = _emit(actions_out, count, cap, defs.ACT_SELECT, defs.ACT_NONE, int(tgts[i]), defs.ACT_NONE)
            if count < 0:
                return -1
        return count

    # --- STAGE_QM_CHOICE (Resumable battle: Quartermaster optional conversion) ---
    if stage == defs.STAGE_QM_CHOICE:
        uc = int(state[defs.META_AUX_CELL])
        t = int(cells[uc, defs.COL_TYPE])
        rot = int(cells[uc, defs.COL_ROT])
        for d in range(defs.ATTACKS_LEN):
            if (HAS_MELEE[t] and ATTACK_ROT[t, rot, d] > 0) or (HAS_RANGED[t] and RANGED_ROT[t, rot, d] > 0):
                count = _emit(actions_out, count, cap, defs.ACT_MOVE, defs.ACT_NONE, uc, d)
                if count < 0:
                    return -1
        # Optional: skip Quartermaster conversion
        count = _emit(actions_out, count, cap, defs.ACT_END, defs.ACT_NONE, defs.ACT_NONE, defs.ACT_NONE)
        if count < 0:
            return -1
        return count

    # --- STAGE_CLOWN_CHOICE (Resumable battle: Moloch Clown explode vs normal attack) ---
    if stage == defs.STAGE_CLOWN_CHOICE:
        cc = int(state[defs.META_AUX_CELL])
        count = _emit(actions_out, count, cap, defs.ACT_SELECT, defs.ACT_NONE, cc, defs.ACT_NONE)
        if count < 0:
            return -1
        count = _emit(actions_out, count, cap, defs.ACT_END, defs.ACT_NONE, defs.ACT_NONE, defs.ACT_NONE)
        if count < 0:
            return -1
        return count

    return 0


# --------------------------------------------------------------------------- #
# Public JIT API: check_action (exact membership against legal_actions)
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def check_action(state, action) -> int:
    if state[defs.META_DONE] != 0:
        return ERR_DONE
    kind = int(action[defs.ACT_KIND])
    if kind < 0 or kind > defs.ACT_MOVE:
        return ERR_BAD_KIND

    buf = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
    n = legal_actions(state, buf)
    # Note: allow duplicate hand index in hand even if legal_actions canonicalized to first copy
    stage = int(state[defs.META_STAGE])
    if (stage == defs.STAGE_DISCARD or stage == defs.STAGE_PLACE) and kind in (defs.ACT_DISCARD, defs.ACT_PLACE, defs.ACT_TOKEN):
        h = int(action[defs.ACT_HAND])
        p_idx = int(state[defs.META_PLAYER]) - 1
        hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
        if h < 0 or h >= hand_len:
            return ERR_BAD_HAND
        pile_off = defs.PILES_OFF + p_idx * defs.PILE_LEN
        ptr = int(state[defs.PILE_PTR_OFF + p_idx])
        t = state[pile_off + ptr + h]
        # Canonicalize h to first matching hand slot for lookup
        first_h = h
        for prev in range(h):
            if state[pile_off + ptr + prev] == t:
                first_h = prev
                break
        c_a = int(action[defs.ACT_CELL])
        r_a = int(action[defs.ACT_ROT])
        for i in range(n):
            if (
                int(buf[i, defs.ACT_KIND]) == kind
                and int(buf[i, defs.ACT_HAND]) == first_h
                and int(buf[i, defs.ACT_CELL]) == c_a
                and int(buf[i, defs.ACT_ROT]) == r_a
            ):
                return ERR_OK
        return ERR_ILLEGAL_SUBACTION

    for i in range(n):
        if (
            buf[i, 0] == action[0]
            and buf[i, 1] == action[1]
            and buf[i, 2] == action[2]
            and buf[i, 3] == action[3]
        ):
            return ERR_OK
    return ERR_ILLEGAL_SUBACTION


# --------------------------------------------------------------------------- #
# Public JIT API: step_action & apply_action
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _resolve_instant_hit_with_medic(
    state, cells, tgt: int, is_grenade: bool, prebattle_cells, log, log_pos: int, cap: int
) -> int:
    """
    Apply Sniper (1 dmg) or Grenade (destroy) to `tgt`, using the unified mandatory Medic resolver.
    """
    t = int(cells[tgt, defs.COL_TYPE])
    pending = _pending_view(state)
    for c in range(defs.N_CELLS):
        pending[c] = 0
        cells[c, defs.COL_FLAGS] &= ~defs.CFLAG_MEDIC_SAVED

    _copy_cells(cells, prebattle_cells)
    pending[tgt] = int(HP[t]) if is_grenade else 1
    state[defs.META_RETURN_PLAYER] = state[defs.META_PLAYER]
    state[defs.META_BATTLE_INIT] = -1
    state[defs.META_BATTLE_SUBPHASE] = defs.BSUB_MEDIC_P1
    finished, log_pos = battle.resolve_nonbattle_medics_and_deaths(state, log, log_pos)
    if finished:
        return _return_to_place_or_end(state, prebattle_cells, log, log_pos)
    return log_pos


@njit(cache=True, nogil=True)
def _resolve_bomb(state, cells, center_cell: int, prebattle_cells, log, log_pos: int, cap: int) -> int:
    """
    NH 3.0 p. 11, 16: Moloch Bomb / Air Strike hits `center_cell` + all 6 neighbors (7 hexes)
    for 1 wound each (friendly & enemy, NEVER HQs), with full dual-player mandatory Medic checks!
    """
    pending = _pending_view(state)
    for c in range(defs.N_CELLS):
        pending[c] = 0
        cells[c, defs.COL_FLAGS] &= ~defs.CFLAG_MEDIC_SAVED

    _copy_cells(cells, prebattle_cells)
    any_hit = False

    t0 = int(cells[center_cell, defs.COL_TYPE])
    if t0 != defs.T_NONE and not IS_HQ[t0]:
        pending[center_cell] = 1
        any_hit = True
        if log_pos < cap:
            log[log_pos, 0] = defs.EV_BOMB
            log[log_pos, 1] = 0
            log[log_pos, 2] = center_cell
            log[log_pos, 3] = 0
            log[log_pos, 4] = center_cell
            log[log_pos, 5] = 1
            log_pos += 1

    for d in range(defs.N_DIRS):
        nb = board.NEIGHBORS[center_cell, d]
        if nb < 0:
            continue
        tn = int(cells[nb, defs.COL_TYPE])
        if tn != defs.T_NONE and not IS_HQ[tn]:
            pending[nb] = 1
            any_hit = True
            if log_pos < cap:
                log[log_pos, 0] = defs.EV_BOMB
                log[log_pos, 1] = 0
                log[log_pos, 2] = center_cell
                log[log_pos, 3] = d
                log[log_pos, 4] = nb
                log[log_pos, 5] = 1
                log_pos += 1

    if not any_hit:
        return _return_to_place_or_end(state, prebattle_cells, log, log_pos)

    state[defs.META_RETURN_PLAYER] = state[defs.META_PLAYER]
    state[defs.META_BATTLE_INIT] = -1
    state[defs.META_BATTLE_SUBPHASE] = defs.BSUB_MEDIC_P1
    finished, log_pos = battle.resolve_nonbattle_medics_and_deaths(state, log, log_pos)
    if finished:
        return _return_to_place_or_end(state, prebattle_cells, log, log_pos)
    return log_pos


@njit(cache=True, nogil=True)
def _execute_push(cells, enemy_cell: int, dst_cell: int):
    for k in range(defs.CELL_BYTES):
        cells[dst_cell, k] = cells[enemy_cell, k]
        cells[enemy_cell, k] = 0


@njit(cache=True, nogil=True)
def _start_push_for_src_enemy(state, cells, src: int, enemy_cell: int, prebattle_cells, log, log_pos: int) -> int:
    tmp_d = np.empty(3, dtype=np.int8)
    nd = _push_dst_cells(cells, src, enemy_cell, tmp_d)
    if nd == 1:
        _execute_push(cells, enemy_cell, int(tmp_d[0]))
        return _return_to_place_or_end(state, prebattle_cells, log, log_pos)
    # Multiple valid push destinations -> opponent chooses!
    state[defs.META_SRC_CELL] = src
    state[defs.META_AUX_CELL] = enemy_cell
    state[defs.META_RETURN_PLAYER] = state[defs.META_PLAYER]
    state[defs.META_PLAYER] = 3 - int(state[defs.META_PLAYER])
    state[defs.META_STAGE] = defs.STAGE_PUSH_DST
    return log_pos


@njit(cache=True, nogil=True)
def step_action(state, action, alive_buffer, prebattle_cells, log, log_start: int = 0) -> int:
    """Apply ONE legal action in place on `state`. Returns `log_end`."""
    kind = int(action[defs.ACT_KIND])
    stage = int(state[defs.META_STAGE])
    player = int(state[defs.META_PLAYER])
    cells = _cells_view(state)
    cap = log.shape[0]
    log_pos = log_start

    # --- 0. STAGE_MULLIGAN (Bad draw: optional full-hand exchange) ---
    if stage == defs.STAGE_MULLIGAN:
        p_idx = player - 1
        if kind == defs.ACT_END:
            # Keep hand -> proceed to normal DISCARD (if 3 tiles) or PLACE
            hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
            state[defs.META_STAGE] = defs.STAGE_DISCARD if hand_len >= defs.HAND_SIZE else defs.STAGE_PLACE
            return log_pos

        # ACT_DISCARD(0): discard ENTIRE current hand to consumed pile & redraw!
        ptr = int(state[defs.PILE_PTR_OFF + p_idx])
        hand_len = int(state[defs.HAND_LEN_OFF + p_idx])
        state[defs.PILE_PTR_OFF + p_idx] = ptr + hand_len
        state[defs.HAND_LEN_OFF + p_idx] = 0

        target = _draw_target_for_turn(int(state[defs.META_TURN]))
        draw_to(state, player, target)

        new_ptr = int(state[defs.PILE_PTR_OFF + p_idx])
        new_hlen = int(state[defs.HAND_LEN_OFF + p_idx])
        if state[defs.META_PHASE] == defs.PHASE_PLAY:
            if defs.PILE_LEN - new_ptr - new_hlen == 0:
                state[defs.META_PHASE] = defs.PHASE_FINAL
                state[defs.META_FINAL_LEFT] = defs.FINAL_TURNS

        _enter_post_draw_stage(state, player)
        return log_pos

    # --- 1. STAGE_DISCARD ---
    if stage == defs.STAGE_DISCARD:
        _remove_from_hand(state, player, int(action[defs.ACT_HAND]))
        state[defs.META_STAGE] = defs.STAGE_PLACE
        return log_pos

    # --- 2. STAGE_PLACE ---
    if stage == defs.STAGE_PLACE:
        if kind == defs.ACT_END:
            return _end_turn(state, prebattle_cells, log, log_pos)

        if kind == defs.ACT_DISCARD:
            # Per NH 3.0 p. 4: voluntary discard of a drawn tile during STAGE_PLACE
            _remove_from_hand(state, player, int(action[defs.ACT_HAND]))
            state[defs.META_PLACEMENTS_LEFT] = int(state[defs.META_PLACEMENTS_LEFT]) - 1
            if not _has_any_stage_place_action(state):
                return _end_turn(state, prebattle_cells, log, log_pos)
            return log_pos

        if kind == defs.ACT_PLACE:
            hand_idx = int(action[defs.ACT_HAND])
            cell = int(action[defs.ACT_CELL])
            rot = int(action[defs.ACT_ROT])
            t = _remove_from_hand(state, player, hand_idx)

            cells[cell, defs.COL_TYPE] = t
            cells[cell, defs.COL_OWNER] = player
            cells[cell, defs.COL_ROT] = rot % int(ROT_PERIOD[t])
            cells[cell, defs.COL_DMG] = 0
            cells[cell, defs.COL_FLAGS] = 0

            state[defs.META_PLACEMENTS_LEFT] = int(state[defs.META_PLACEMENTS_LEFT]) - 1
            state[defs.META_RETURN_PLAYER] = player

            if state[defs.META_PHASE] == defs.PHASE_SETUP:
                return _end_turn(state, prebattle_cells, log, log_pos)

            if _board_is_full(cells):
                _copy_cells(cells, prebattle_cells)
                finished, log_pos = battle.start_battle(state, defs.BREASON_BOARD_FULL, log, log_pos)
                if finished:
                    return _after_battle_finished(state, prebattle_cells, log, log_pos)
                return log_pos

            if not _has_any_stage_place_action(state):
                return _end_turn(state, prebattle_cells, log, log_pos)
            return log_pos

        if kind == defs.ACT_TOKEN:
            t = _remove_from_hand(state, player, int(action[defs.ACT_HAND]))
            tk = int(TOKEN_KIND[t])
            state[defs.META_PLACEMENTS_LEFT] = int(state[defs.META_PLACEMENTS_LEFT]) - 1
            state[defs.META_RETURN_PLAYER] = player
            state[defs.META_ACTIVE_TOKEN] = tk

            if tk == defs.ATOK_BATTLE:
                _copy_cells(cells, prebattle_cells)
                finished, log_pos = battle.start_battle(state, defs.BREASON_TOKEN, log, log_pos)
                if finished:
                    return _after_battle_finished(state, prebattle_cells, log, log_pos)
                return log_pos

            is_netted = np.empty(defs.N_CELLS, dtype=np.int8)
            bm = np.empty(defs.N_CELLS, dtype=np.int8)
            br = np.empty(defs.N_CELLS, dtype=np.int8)
            bi = np.empty(defs.N_CELLS, dtype=np.int8)
            ht = np.empty(defs.N_CELLS, dtype=np.int8)
            hm = np.empty(defs.N_CELLS, dtype=np.int8)
            hq = np.empty(defs.N_CELLS, dtype=np.int8)
            ea = np.empty(defs.N_CELLS, dtype=np.int8)
            mo = np.empty(defs.N_CELLS, dtype=np.int8)
            hr = np.empty(3, dtype=np.int8)
            battle.compute_board_modifiers(cells, is_netted, bm, br, bi, ht, hm, hq, ea, mo, hr)

            if tk == defs.ATOK_MOVE:
                # Auto-skip STAGE_MOVE_SRC if only 1 movable own tile exists (incl. HQ per NH 3.0)
                only_c = -1
                cnt = 0
                for c in range(defs.N_CELLS):
                    if cells[c, defs.COL_OWNER] == player and is_netted[c] == 0:
                        if _unit_has_move_dst(cells, c):
                            only_c = c
                            cnt += 1
                if cnt == 1:
                    state[defs.META_SRC_CELL] = only_c
                    state[defs.META_STAGE] = defs.STAGE_MOVE_DST
                else:
                    state[defs.META_STAGE] = defs.STAGE_MOVE_SRC
                return log_pos

            if tk == defs.ATOK_SNIPER:
                enemy = defs.OWNER_P2 if player == defs.OWNER_P1 else defs.OWNER_P1
                only_c = -1
                cnt = 0
                for c in range(defs.N_CELLS):
                    if cells[c, defs.COL_OWNER] == enemy and not IS_HQ[cells[c, defs.COL_TYPE]]:
                        only_c = c
                        cnt += 1
                if cnt == 1:
                    return _resolve_instant_hit_with_medic(
                        state, cells, only_c, False, prebattle_cells, log, log_pos, cap
                    )
                state[defs.META_STAGE] = defs.STAGE_SELECT_TARGET
                return log_pos

            if tk == defs.ATOK_GRENADE:
                enemy = defs.OWNER_P2 if player == defs.OWNER_P1 else defs.OWNER_P1
                hc = hq_cell(state, player)
                only_c = -1
                cnt = 0
                for d in range(defs.N_DIRS):
                    nb = board.NEIGHBORS[hc, d]
                    if nb >= 0 and cells[nb, defs.COL_OWNER] == enemy and not IS_HQ[cells[nb, defs.COL_TYPE]]:
                        only_c = nb
                        cnt += 1
                if cnt == 1:
                    return _resolve_instant_hit_with_medic(
                        state, cells, only_c, True, prebattle_cells, log, log_pos, cap
                    )
                state[defs.META_STAGE] = defs.STAGE_SELECT_TARGET
                return log_pos

            if tk == defs.ATOK_PUSH_BACK:
                tmp_e = np.empty(defs.N_DIRS, dtype=np.int8)
                only_src = -1
                src_cnt = 0
                for c in range(defs.N_CELLS):
                    if _pusher_valid_enemies(cells, c, player, is_netted, tmp_e) > 0:
                        only_src = c
                        src_cnt += 1
                if src_cnt == 1:
                    ne = _pusher_valid_enemies(cells, only_src, player, is_netted, tmp_e)
                    if ne == 1:
                        return _start_push_for_src_enemy(
                            state, cells, only_src, int(tmp_e[0]), prebattle_cells, log, log_pos
                        )
                    state[defs.META_SRC_CELL] = only_src
                    state[defs.META_STAGE] = defs.STAGE_PUSH_ENEMY
                else:
                    state[defs.META_STAGE] = defs.STAGE_PUSH_SRC
                return log_pos

            if tk == defs.ATOK_BOMB:
                state[defs.META_STAGE] = defs.STAGE_SELECT_TARGET
                return log_pos

        if kind == defs.ACT_SELECT:
            # Board-initiated move (prefer Transport before innate Mobility so unit keeps Mobility if moving away)
            src = int(action[defs.ACT_CELL])
            is_netted = np.empty(defs.N_CELLS, dtype=np.int8)
            bm = np.empty(defs.N_CELLS, dtype=np.int8)
            br = np.empty(defs.N_CELLS, dtype=np.int8)
            bi = np.empty(defs.N_CELLS, dtype=np.int8)
            ht = np.empty(defs.N_CELLS, dtype=np.int8)
            hm = np.empty(defs.N_CELLS, dtype=np.int8)
            hq = np.empty(defs.N_CELLS, dtype=np.int8)
            ea = np.empty(defs.N_CELLS, dtype=np.int8)
            mo = np.empty(defs.N_CELLS, dtype=np.int8)
            hr = np.empty(3, dtype=np.int8)
            battle.compute_board_modifiers(cells, is_netted, bm, br, bi, ht, hm, hq, ea, mo, hr)

            flags = int(cells[src, defs.COL_FLAGS])
            if ht[src] != 0 and (flags & defs.CFLAG_USED_TRANSPORT) == 0:
                state[defs.META_ACTIVE_TOKEN] = defs.ATOK_BOARD_TRANSPORT
            else:
                state[defs.META_ACTIVE_TOKEN] = defs.ATOK_BOARD_MOBILITY
            state[defs.META_RETURN_PLAYER] = player
            state[defs.META_SRC_CELL] = src
            state[defs.META_STAGE] = defs.STAGE_MOVE_DST
            return log_pos

    # --- 3. STAGE_SELECT_TARGET (Sniper / Grenade / Bomb) ---
    if stage == defs.STAGE_SELECT_TARGET:
        tgt = int(action[defs.ACT_CELL])
        atok = int(state[defs.META_ACTIVE_TOKEN])
        if atok == defs.ATOK_SNIPER:
            return _resolve_instant_hit_with_medic(
                state, cells, tgt, False, prebattle_cells, log, log_pos, cap
            )
        if atok == defs.ATOK_GRENADE:
            return _resolve_instant_hit_with_medic(
                state, cells, tgt, True, prebattle_cells, log, log_pos, cap
            )
        if atok == defs.ATOK_BOMB:
            return _resolve_bomb(state, cells, tgt, prebattle_cells, log, log_pos, cap)
        return _return_to_place_or_end(state, prebattle_cells, log, log_pos)

    # --- 4. STAGE_MOVE_SRC ---
    if stage == defs.STAGE_MOVE_SRC:
        state[defs.META_SRC_CELL] = int(action[defs.ACT_CELL])
        state[defs.META_STAGE] = defs.STAGE_MOVE_DST
        return log_pos

    # --- 5. STAGE_MOVE_DST ---
    if stage == defs.STAGE_MOVE_DST:
        src = int(state[defs.META_SRC_CELL])
        dst = int(action[defs.ACT_CELL])
        rot = int(action[defs.ACT_ROT])
        atok = int(state[defs.META_ACTIVE_TOKEN])

        t = int(cells[src, defs.COL_TYPE])
        own = int(cells[src, defs.COL_OWNER])
        dmg = int(cells[src, defs.COL_DMG])
        flags = int(cells[src, defs.COL_FLAGS])

        if atok == defs.ATOK_BOARD_TRANSPORT:
            flags |= defs.CFLAG_USED_TRANSPORT
        elif atok == defs.ATOK_BOARD_MOBILITY:
            flags |= defs.CFLAG_USED_MOBILITY

        if dst != src:
            for k in range(defs.CELL_BYTES):
                cells[src, k] = 0

        cells[dst, defs.COL_TYPE] = t
        cells[dst, defs.COL_OWNER] = own
        cells[dst, defs.COL_ROT] = rot % int(ROT_PERIOD[t])
        cells[dst, defs.COL_DMG] = dmg
        cells[dst, defs.COL_FLAGS] = flags
        return _return_to_place_or_end(state, prebattle_cells, log, log_pos)

    # --- 6. STAGE_PUSH_SRC ---
    if stage == defs.STAGE_PUSH_SRC:
        src = int(action[defs.ACT_CELL])
        is_netted = np.empty(defs.N_CELLS, dtype=np.int8)
        bm = np.empty(defs.N_CELLS, dtype=np.int8)
        br = np.empty(defs.N_CELLS, dtype=np.int8)
        bi = np.empty(defs.N_CELLS, dtype=np.int8)
        ht = np.empty(defs.N_CELLS, dtype=np.int8)
        hm = np.empty(defs.N_CELLS, dtype=np.int8)
        hq = np.empty(defs.N_CELLS, dtype=np.int8)
        ea = np.empty(defs.N_CELLS, dtype=np.int8)
        mo = np.empty(defs.N_CELLS, dtype=np.int8)
        hr = np.empty(3, dtype=np.int8)
        battle.compute_board_modifiers(cells, is_netted, bm, br, bi, ht, hm, hq, ea, mo, hr)

        tmp_e = np.empty(defs.N_DIRS, dtype=np.int8)
        ne = _pusher_valid_enemies(cells, src, player, is_netted, tmp_e)
        if ne == 1:
            return _start_push_for_src_enemy(
                state, cells, src, int(tmp_e[0]), prebattle_cells, log, log_pos
            )
        state[defs.META_SRC_CELL] = src
        state[defs.META_STAGE] = defs.STAGE_PUSH_ENEMY
        return log_pos

    # --- 7. STAGE_PUSH_ENEMY ---
    if stage == defs.STAGE_PUSH_ENEMY:
        src = int(state[defs.META_SRC_CELL])
        en_c = int(action[defs.ACT_CELL])
        return _start_push_for_src_enemy(state, cells, src, en_c, prebattle_cells, log, log_pos)

    # --- 8. STAGE_PUSH_DST (opponent picks dst) ---
    if stage == defs.STAGE_PUSH_DST:
        en_c = int(state[defs.META_AUX_CELL])
        dst = int(action[defs.ACT_CELL])
        _execute_push(cells, en_c, dst)
        return _return_to_place_or_end(state, prebattle_cells, log, log_pos)

    # --- 9. STAGE_MEDIC_PICK (Mandatory Medic: battle OR Bomb / Sniper / Grenade) ---
    if stage == defs.STAGE_MEDIC_PICK:
        m_cell = int(action[defs.ACT_CELL])
        pending = _pending_view(state)
        is_netted = np.empty(defs.N_CELLS, dtype=np.int8)
        bm = np.empty(defs.N_CELLS, dtype=np.int8)
        br = np.empty(defs.N_CELLS, dtype=np.int8)
        bi = np.empty(defs.N_CELLS, dtype=np.int8)
        ht = np.empty(defs.N_CELLS, dtype=np.int8)
        hm = np.empty(defs.N_CELLS, dtype=np.int8)
        hq = np.empty(defs.N_CELLS, dtype=np.int8)
        ea = np.empty(defs.N_CELLS, dtype=np.int8)
        mo = np.empty(defs.N_CELLS, dtype=np.int8)
        hr = np.empty(3, dtype=np.int8)
        battle.compute_board_modifiers(cells, is_netted, bm, br, bi, ht, hm, hq, ea, mo, hr)

        tgts = np.empty(defs.N_DIRS, dtype=np.int8)
        nt = battle.medic_protected_wounded(cells, pending, is_netted, mo, m_cell, tgts)
        if nt == 1:
            in_battle = int(state[defs.META_BATTLE_INIT]) >= 0
            rnd = int(state[defs.META_BATTLE_INIT]) if in_battle else 0
            log_pos = battle.apply_medic_save(
                cells, pending, m_cell, int(tgts[0]), rnd,
                is_netted, bm, br, bi, ea, mo, in_battle, log, log_pos, cap,
            )
            if in_battle:
                finished, log_pos = battle.battle_resume(state, log, log_pos)
                if finished:
                    return _after_battle_finished(state, prebattle_cells, log, log_pos)
                return log_pos
            finished, log_pos = battle.resolve_nonbattle_medics_and_deaths(state, log, log_pos)
            if finished:
                return _return_to_place_or_end(state, prebattle_cells, log, log_pos)
            return log_pos

        state[defs.META_SRC_CELL] = m_cell
        state[defs.META_STAGE] = defs.STAGE_MEDIC_TARGET
        return log_pos

    # --- 10. STAGE_MEDIC_TARGET (Resumable battle OR Bomb) ---
    if stage == defs.STAGE_MEDIC_TARGET:
        m_cell = int(state[defs.META_SRC_CELL])
        u_cell = int(action[defs.ACT_CELL])
        pending = _pending_view(state)
        is_netted = np.empty(defs.N_CELLS, dtype=np.int8)
        bm = np.empty(defs.N_CELLS, dtype=np.int8)
        br = np.empty(defs.N_CELLS, dtype=np.int8)
        bi = np.empty(defs.N_CELLS, dtype=np.int8)
        ht = np.empty(defs.N_CELLS, dtype=np.int8)
        hm = np.empty(defs.N_CELLS, dtype=np.int8)
        hq = np.empty(defs.N_CELLS, dtype=np.int8)
        ea = np.empty(defs.N_CELLS, dtype=np.int8)
        mo = np.empty(defs.N_CELLS, dtype=np.int8)
        hr = np.empty(3, dtype=np.int8)
        battle.compute_board_modifiers(cells, is_netted, bm, br, bi, ht, hm, hq, ea, mo, hr)
        in_battle = int(state[defs.META_BATTLE_INIT]) >= 0
        rnd = int(state[defs.META_BATTLE_INIT]) if in_battle else 0
        log_pos = battle.apply_medic_save(
            cells, pending, m_cell, u_cell, rnd,
            is_netted, bm, br, bi, ea, mo, in_battle, log, log_pos, cap,
        )
        if in_battle:
            finished, log_pos = battle.battle_resume(state, log, log_pos)
            if finished:
                return _after_battle_finished(state, prebattle_cells, log, log_pos)
            return log_pos
        finished, log_pos = battle.resolve_nonbattle_medics_and_deaths(state, log, log_pos)
        if finished:
            return _return_to_place_or_end(state, prebattle_cells, log, log_pos)
        return log_pos

    # --- 11. STAGE_QM_CHOICE (Resumable battle) ---
    if stage == defs.STAGE_QM_CHOICE:
        uc = int(state[defs.META_AUX_CELL])
        fl = int(cells[uc, defs.COL_FLAGS]) & 0xFF
        if kind == defs.ACT_MOVE:
            conv_dir = int(action[defs.ACT_ROT])
            fl = (fl | defs.CFLAG_QM_DONE) & ~defs.CFLAG_QM_DIR_MASK
            fl |= (conv_dir + 1) << defs.CFLAG_QM_DIR_SHIFT
        else:
            # Skipping Quartermaster (ACT_END) only skips the current initiative phase;
            # on multi-init units, QM stays available in later phases until actually used!
            if IS_CLOWN[cells[uc, defs.COL_TYPE]] != 0:
                fl |= defs.CFLAG_QM_DONE
            else:
                fl = (fl & ~defs.CFLAG_QM_DIR_MASK) | (defs.CFLAG_QM_SKIP_RAW << defs.CFLAG_QM_DIR_SHIFT)
        cells[uc, defs.COL_FLAGS] = fl - 256 if fl >= 128 else fl
        finished, log_pos = battle.battle_resume(state, log, log_pos)
        if finished:
            return _after_battle_finished(state, prebattle_cells, log, log_pos)
        return log_pos

    # --- 12. STAGE_CLOWN_CHOICE (Resumable battle: Moloch Clown) ---
    if stage == defs.STAGE_CLOWN_CHOICE:
        cc = int(state[defs.META_AUX_CELL])
        done_bit = defs.BFLAG_CLOWN_P1_DONE if player == defs.OWNER_P1 else defs.BFLAG_CLOWN_P2_DONE
        state[defs.META_BATTLE_FLAGS] = int(state[defs.META_BATTLE_FLAGS]) | done_bit
        if kind == defs.ACT_SELECT:
            fl = (int(cells[cc, defs.COL_FLAGS]) & 0xFF) & ~defs.CFLAG_QM_DIR_MASK
            fl |= defs.CFLAG_CLOWN_EXPLODE_RAW << defs.CFLAG_QM_DIR_SHIFT
            cells[cc, defs.COL_FLAGS] = fl - 256 if fl >= 128 else fl
        finished, log_pos = battle.battle_resume(state, log, log_pos)
        if finished:
            return _after_battle_finished(state, prebattle_cells, log, log_pos)
        return log_pos

    return log_pos


@njit(cache=True, nogil=True)
def apply_action(state, action, out_state, alive_buffer, prebattle_cells, log) -> int:
    """Pure functional step: copy `state` -> `out_state` and apply `action`."""
    for i in range(defs.STATE_LEN):
        out_state[i] = state[i]
    return step_action(out_state, action, alive_buffer, prebattle_cells, log, 0)
