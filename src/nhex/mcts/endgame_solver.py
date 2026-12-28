"""
nhex.mcts.endgame_solver: exact Numba alpha-beta solver for deterministic
PHASE_FINAL endgames.

Deterministic conditions
------------------------
1. `phase == PHASE_FINAL` and `final_left == 1`:
   No future draws remain. Only the active player's remaining 1..3 actions
   and the automatic Final Battle remain -> tiny tree (~500..5,000 leaves),
   solved to exact perfection in ~1..3 ms.
2. `phase == PHASE_FINAL` and `final_left == 2` and `opp_deck_left <= max(0, 3 - opp_hand_len)`:
   The opponent will draw their entire remaining pile without randomness ->
   100% deterministic. Solved exactly if within `max_nodes` budget; otherwise
   returns `solved=False` so caller falls back to MCTS/policy cleanly.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .. import defs
from ..engine import rules


@njit(cache=True, nogil=True)
def can_solve_endgame(state) -> bool:
    if state[defs.META_DONE] != 0:
        return False
    phase = int(state[defs.META_PHASE])
    if phase != defs.PHASE_FINAL and phase != defs.PHASE_OVERTIME:
        return False
    if int(state[defs.META_STAGE]) == defs.STAGE_MULLIGAN:
        # Mulligan draws from undrawn pile -> only deterministic if <=1 tile undrawn
        me_idx = int(state[defs.META_PLAYER]) - 1
        me_left = defs.PILE_LEN - int(state[defs.PILE_PTR_OFF + me_idx]) - int(state[defs.HAND_LEN_OFF + me_idx])
        if me_left > 1:
            return False

    final_left = int(state[defs.META_FINAL_LEFT])
    me = int(state[defs.META_PLAYER])
    me_idx = me - 1
    me_left = defs.PILE_LEN - int(state[defs.PILE_PTR_OFF + me_idx]) - int(state[defs.HAND_LEN_OFF + me_idx])

    if phase == defs.PHASE_OVERTIME:
        if final_left <= 1:
            return True
        if final_left == 2:
            opp_idx = (3 - me) - 1
            opp_hlen = int(state[defs.HAND_LEN_OFF + opp_idx])
            opp_left = defs.PILE_LEN - int(state[defs.PILE_PTR_OFF + opp_idx]) - opp_hlen
            draw_need = defs.HAND_SIZE - opp_hlen
            if draw_need < 0:
                draw_need = 0
            return opp_left <= draw_need
        return False

    # PHASE_FINAL: tie after Final Battle can trigger PHASE_OVERTIME, so require
    # no multi-card random draws remaining for either player if overtime occurs.
    if final_left <= 1:
        return me_left <= 1
    if final_left == 2:
        opp_idx = (3 - me) - 1
        opp_hlen = int(state[defs.HAND_LEN_OFF + opp_idx])
        opp_left = defs.PILE_LEN - int(state[defs.PILE_PTR_OFF + opp_idx]) - opp_hlen
        draw_need = defs.HAND_SIZE - opp_hlen
        if draw_need < 0:
            draw_need = 0
        return me_left == 0 and opp_left <= draw_need
    return False


@njit(cache=True, nogil=True)
def _terminal_score(state, root_player: int) -> float:
    """
    Exact terminal utility for `root_player`:
      win  -> +1000 + (hp_me - hp_opp)
      draw ->     0
      loss -> -1000 + (hp_me - hp_opp)
    """
    opp = 3 - root_player
    w = int(state[defs.META_WINNER])
    hp_diff = float(rules.hq_hp(state, root_player) - rules.hq_hp(state, opp))
    if w == root_player:
        return 1000.0 + hp_diff
    if w == defs.WINNER_DRAW:
        return 0.0
    return -1000.0 + hp_diff


# Note: recursive JIT functions must NOT use cache=True on Windows (Numba ASLR crash on .nbc reload)
@njit(nogil=True)
def _alphabeta(
    state,
    root_player: int,
    alpha: float,
    beta: float,
    nodes_counter,
    max_nodes: int,
    depth_left: int,
) -> float:
    nodes_counter[0] += 1
    if nodes_counter[0] > max_nodes:
        return 0.0

    if state[defs.META_DONE] != 0:
        return _terminal_score(state, root_player)

    if depth_left <= 0:
        nodes_counter[0] = max_nodes + 1
        return 0.0

    actions = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
    n = rules.legal_actions(state, actions)
    if n <= 0:
        return 0.0

    maximize = int(state[defs.META_PLAYER]) == root_player
    alive_buf = np.empty(defs.N_CELLS, dtype=np.int8)
    prebattle = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)
    child = np.empty(defs.STATE_LEN, dtype=np.int8)

    if maximize:
        best = -1e30
        for i in range(n):
            rules.apply_action(state, actions[i], child, alive_buf, prebattle, dummy_log)
            val = _alphabeta(child, root_player, alpha, beta, nodes_counter, max_nodes, depth_left - 1)
            if nodes_counter[0] > max_nodes:
                return 0.0
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    else:
        best = 1e30
        for i in range(n):
            rules.apply_action(state, actions[i], child, alive_buf, prebattle, dummy_log)
            val = _alphabeta(child, root_player, alpha, beta, nodes_counter, max_nodes, depth_left - 1)
            if nodes_counter[0] > max_nodes:
                return 0.0
            if val < best:
                best = val
            if best < beta:
                beta = best
            if alpha >= beta:
                break
        return best


@njit(nogil=True)
def solve_endgame_jit(state, max_nodes: int, out_action) -> tuple[bool, float, int]:
    """
    Attempt exact alpha-beta solve for a deterministic endgame state.
    Returns `(solved, exact_score, nodes_visited)`.
    """
    if not can_solve_endgame(state):
        return False, 0.0, 0

    root_player = int(state[defs.META_PLAYER])
    actions = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
    n = rules.legal_actions(state, actions)
    if n <= 0:
        return False, 0.0, 0

    if n == 1:
        for k in range(defs.ACTION_LEN):
            out_action[k] = actions[0, k]
        return True, 0.0, 1

    nodes_counter = np.zeros(1, dtype=np.int64)
    alive_buf = np.empty(defs.N_CELLS, dtype=np.int8)
    prebattle = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)
    child = np.empty(defs.STATE_LEN, dtype=np.int8)

    alpha = -1e30
    beta = 1e30
    best_i = 0
    best_val = -1e30

    for i in range(n):
        rules.apply_action(state, actions[i], child, alive_buf, prebattle, dummy_log)
        val = _alphabeta(child, root_player, alpha, beta, nodes_counter, max_nodes, 20)
        if nodes_counter[0] > max_nodes:
            return False, 0.0, int(nodes_counter[0])
        if val > best_val:
            best_val = val
            best_i = i
        if best_val > alpha:
            alpha = best_val

    for k in range(defs.ACTION_LEN):
        out_action[k] = actions[best_i, k]
    return True, best_val, int(nodes_counter[0])


def solve_endgame(
    state: np.ndarray,
    max_nodes: int = 50_000,
) -> tuple[bool, np.ndarray | None, float, int]:
    """Python convenience wrapper returning `(solved, action_or_none, score, nodes)`."""
    out = np.empty(defs.ACTION_LEN, dtype=np.int8)
    solved, score, nodes = solve_endgame_jit(state, int(max_nodes), out)
    if not solved:
        return False, None, 0.0, int(nodes)
    return True, out, float(score), int(nodes)
